// ============================================================================
// Pan-Tompkins QRS detection accelerator  (step 5.2: shared-memory master)
//  - PORT-B MASTER of the shared memory (req / gnt / rvalid, same protocol as cnn_accel)
//  - Reads the ECG ring buffer directly, 2 samples per 32-bit word -> N/2 reads, no copying
//  - 6-stage pipeline, up to 1 sample per clock: LPF -> HPF -> d/dt -> x^2 -> MWI -> peak.
//    Every stage moves on a valid flag, so the pipeline tolerates gaps (grant withheld).
//  - Adaptive thresholds (SPKI/NPKI), 200 ms refractory, RR-based searchback
//  - Writes every R-peak (absolute sample number) into the shared-memory peak list:
//    1 word write per beat. No result RAM inside the accelerator any more.
//  Bit-exact with tools/pt_golden.py and sw_pan_tompkins() in fw/main.c
//
// Register map (CPU side, byte offsets from 0x3000_0000)
//   0x00 CTRL       W  bit0 = start (self clearing)
//   0x04 STATUS     R  bit0 busy, bit1 done, bit2 peak-list overflow, bit3 write overrun
//   0x08 SRC        RW first sample number (sample n is in ring word (n>>1)&MASK, half n&1)
//   0x0C LEN        RW number of samples (<= 65535)
//   0x10 NPEAKS     R  number of R-peaks written to the peak list
//   0x14 CYCLES     R  clock cycles of the last run
//   0x18 SPKI       R  final signal-peak estimate   (debug)
//   0x1C NPKI       R  final noise-peak estimate    (debug)
//   0x20 PEAK_ADDR  RW word address of the peak list in shared memory   (reset 0x4800)
//   0x24 RING_BASE  RW word address of the ECG ring buffer              (reset 0x6000)
//   0x28 RING_MASK  RW ring size in words - 1                           (reset 0x1FFF)
//   0x2C SHM_READS  R  shared-memory reads of the last run
//   0x30 SHM_WRITES R  shared-memory writes of the last run
//   0x34 STALLS     R  cycles a request waited for the grant
// ============================================================================
module pan_tompkins_accel #(
    parameter LEARN   = 400,
    parameter REFRACT = 40,
    parameter DELAY   = 38,
    parameter PK_AW   = 9      // peak list: 512 entries
)(
    input             clk,
    input             rst,
    // CPU register interface (1-cycle read latency)
    input             sel,
    input             we,
    input      [12:0] addr,     // byte address inside 8 KB window
    input      [31:0] wdata,
    output     [31:0] rdata,
    // shared-memory port-B master
    output            m_req,
    output            m_we,
    output     [14:0] m_addr,
    output     [31:0] m_wdata,
    input             m_gnt,
    input      [31:0] m_rdata,
    input             m_rvalid,
    output            irq_done
);
    // ---------------------------------------------------------------- regs
    reg [31:0]   src_reg;
    reg [15:0]   len_reg;
    reg [14:0]   peak_base, ring_base, ring_mask;
    reg          busy, done, ovf, overrun;
    reg [31:0]   cycles, n_reads, n_writes, n_stalls;
    reg [PK_AW:0] npeaks;

    // ---- fetch: word reads -> 4-word FIFO -> unpack 2 samples per word
    reg [31:0] rd_word;          // next ring word number to read ((sample >> 1), not masked)
    reg [15:0] rd_left;          // words still to read
    reg [2:0]  inflight;         // words read and not yet unpacked (issued + in FIFO), <= 4
    reg [31:0] fifo [0:3];
    reg [1:0]  f_wp, f_rp;
    reg [2:0]  f_cnt;
    reg [31:0] sn;               // sample number of the next sample to unpack
    reg [15:0] emit_left;        // samples still to unpack
    reg signed [15:0] smp_q;     // sample entering the pipeline
    reg        v0;               // smp_q valid this cycle
    // ---- peak write (one pending word)
    reg        wr_pend;
    reg [14:0] wr_addr;
    reg [31:0] wr_data;
    reg        pipe_end;         // last sample left the peak detector
    wire       start = sel & we & (addr[12:2] == 11'd0) & wdata[0] & ~busy;

    // master port: a pending peak write goes first, then word reads while the FIFO has room
    wire       want_rd = busy && rd_left != 0 && inflight != 3'd4;
    assign m_req   = wr_pend || want_rd;
    assign m_we    = wr_pend;
    assign m_addr  = wr_pend ? wr_addr : ring_base + (rd_word[14:0] & ring_mask);
    assign m_wdata = wr_data;
    wire       rd_go = m_req && m_gnt && !wr_pend;            // read issued this cycle
    wire       wr_go = m_req && m_gnt &&  wr_pend;            // write done this cycle
    wire       pop   = busy && f_cnt != 0 && emit_left != 0 && (sn[0] || emit_left == 16'd1);
    wire       emit  = busy && f_cnt != 0 && emit_left != 0;
    wire [31:0] head = fifo[f_rp];

    // ---------------------------------------------------------------- pipeline storage
    reg signed [31:0] xh   [1:12];   // input history
    reg signed [31:0] y1_d1, y1_d2;
    reg signed [31:0] lpf;  reg v1;
    reg signed [31:0] uh   [1:32];   // LPF history
    reg signed [31:0] s;
    reg signed [31:0] hpf;  reg v2;
    reg signed [31:0] wh   [1:4];    // HPF history
    reg signed [31:0] der;  reg v3;
    reg signed [31:0] sq;   reg v4;
    reg signed [31:0] qh   [1:32];   // squared history
    reg signed [31:0] qsum;
    reg signed [31:0] mwi;  reg v5;

    // peak detector
    reg [15:0]        n;
    reg signed [31:0] learn_max, spki, npki, cur_max, prev;
    reg [15:0]        cur_idx, last_idx;
    reg               rising, have_last;
    reg [15:0]        rr_avg;  reg rr_valid;           // running RR average (samples)
    reg signed [31:0] cand_amp; reg [15:0] cand_idx; reg cand_valid;   // best noise peak
    reg               pend;    reg signed [31:0] pk_p; reg [15:0] pki_p; // peak awaiting decision

    integer i;

    // ---------------------------------------------------------------- combinational datapath
    wire signed [31:0] x_in = {{16{smp_q[15]}}, smp_q};
    wire signed [31:0] y1   = (y1_d1 <<< 1) - y1_d2 + x_in - (xh[6] <<< 1) + xh[12];
    wire signed [31:0] s_n  = s + lpf - uh[32];
    wire signed [31:0] hp_n = ((uh[16] <<< 5) - s_n) >>> 5;   // uh[16] = u[n-16]
    wire signed [31:0] d_raw= ((hpf <<< 1) + wh[1] - wh[3] - (wh[4] <<< 1)) >>> 3;
    wire signed [31:0] d_sh = d_raw >>> 2;
    wire signed [31:0] d_n  = (d_sh >  32'sd16383) ?  32'sd16383 :
                              (d_sh < -32'sd16383) ? -32'sd16383 : d_sh;
    wire signed [15:0] der16 = der[15:0];                       // |der| <= 16383
    wire signed [31:0] q_n  = (der16 * der16) >>> 3;
    wire signed [31:0] qs_n = qsum + sq - qh[32];
    wire signed [31:0] m    = mwi;

    // peak detector combinational
    wire signed [31:0] lm_n   = (m > learn_max) ? m : learn_max;
    wire signed [31:0] thr    = npki + ((spki - npki) >>> 2);
    wire        [15:0] rr_lim = rr_avg + (rr_avg >> 1) + (rr_avg >> 3);   // ~1.66 x RR avg
    wire               sb     = have_last && rr_valid && cand_valid && (n - last_idx > rr_lim) &&
                                (cand_amp > (thr >>> 1)) && (cand_idx - last_idx > REFRACT);
    wire               p_sig  = !sb && pend && (pk_p > thr);
    wire               p_qrs  = p_sig && (!have_last || (pki_p - last_idx > REFRACT));
    wire               p_noi  = !sb && pend && !(pk_p > thr);
    wire               accept = sb || p_qrs;
    wire        [15:0] acc_idx = sb ? cand_idx : pki_p;
    wire signed [31:0] acc_amp = sb ? cand_amp : pk_p;
    wire signed [31:0] spki_n  = sb ? spki + ((acc_amp - spki) >>> 2) : spki + ((acc_amp - spki) >>> 3);
    wire        [15:0] rr      = acc_idx - last_idx;
    wire signed [17:0] rr_diff = $signed({2'b00, rr}) - $signed({2'b00, rr_avg});
    wire signed [17:0] rr_step = rr_diff >>> 3;                         // (rr - avg) / 8, floor
    wire               fall   = rising && !(m > cur_max) && (m < cur_max - (cur_max >>> 2));

    wire       pk_acc = v5 && accept;                          // a beat is accepted this cycle

    // ---------------------------------------------------------------- control + pipeline
    always @(posedge clk) begin
        if (rst) begin
            busy <= 0; done <= 0; ovf <= 0; overrun <= 0; src_reg <= 0; len_reg <= 0;
            peak_base <= 15'h4800; ring_base <= 15'h6000; ring_mask <= 15'h1FFF;
            v0 <= 0; v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0;
            cycles <= 0; npeaks <= 0; n_reads <= 0; n_writes <= 0; n_stalls <= 0;
            rd_left <= 0; inflight <= 0; f_cnt <= 0; f_wp <= 0; f_rp <= 0; emit_left <= 0;
            wr_pend <= 0; pipe_end <= 0;
        end else begin
            // register writes
            if (sel && we && addr[12:2] == 11'd2) src_reg   <= wdata;
            if (sel && we && addr[12:2] == 11'd3) len_reg   <= wdata[15:0];
            if (sel && we && addr[12:2] == 11'd8) peak_base <= wdata[14:0];
            if (sel && we && addr[12:2] == 11'd9) ring_base <= wdata[14:0];
            if (sel && we && addr[12:2] == 11'd10) ring_mask <= wdata[14:0];

            // ------------- start: clear all state
            if (start) begin
                busy <= (len_reg != 0); done <= (len_reg == 0); ovf <= 0; overrun <= 0;
                cycles <= 0; npeaks <= 0; n_reads <= 0; n_writes <= 0; n_stalls <= 0;
                rd_word <= src_reg >> 1;
                rd_left <= ((src_reg + len_reg - 1) >> 1) - (src_reg >> 1) + 1;   // words to read
                inflight <= 0; f_cnt <= 0; f_wp <= 0; f_rp <= 0;
                sn <= src_reg; emit_left <= len_reg;
                wr_pend <= 0; pipe_end <= 0;
                v0 <= 0; v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0;
                for (i = 1; i <= 12; i = i + 1) xh[i] <= 0;
                for (i = 1; i <= 32; i = i + 1) begin uh[i] <= 0; qh[i] <= 0; end
                for (i = 1; i <= 4;  i = i + 1) wh[i] <= 0;
                y1_d1 <= 0; y1_d2 <= 0; s <= 0; qsum <= 0;
                n <= 0; learn_max <= 0; spki <= 0; npki <= 0; cur_max <= 0; prev <= 0;
                cur_idx <= 0; last_idx <= 0; rising <= 0; have_last <= 0;
                rr_avg <= 0; rr_valid <= 0; cand_amp <= 0; cand_idx <= 0; cand_valid <= 0;
                pend <= 0; pk_p <= 0; pki_p <= 0;
            end else if (busy) begin
                cycles <= cycles + 1;

                // ------------- stage 0a: word reads from the ECG ring (shared memory port B)
                if (rd_go) begin rd_word <= rd_word + 1'b1; rd_left <= rd_left - 1'b1; n_reads <= n_reads + 1; end
                if (m_req && !m_gnt) n_stalls <= n_stalls + 1;
                inflight <= inflight + rd_go - pop;
                if (m_rvalid) begin fifo[f_wp] <= m_rdata; f_wp <= f_wp + 1'b1; end
                f_cnt <= f_cnt + m_rvalid - pop;
                if (pop) f_rp <= f_rp + 1'b1;
                // ------------- stage 0b: unpack one 16-bit sample per clock (even n = bits 15:0)
                v0 <= emit;
                if (emit) begin
                    smp_q <= sn[0] ? head[31:16] : head[15:0];
                    sn <= sn + 1; emit_left <= emit_left - 1'b1;
                end
                // ------------- peak write to the shared-memory peak list
                if (wr_go) begin wr_pend <= 0; n_writes <= n_writes + 1; end
                if (pk_acc && !npeaks[PK_AW]) begin
                    if (wr_pend && !wr_go) overrun <= 1;              // previous write not done yet
                    wr_pend <= 1;
                    wr_addr <= peak_base + npeaks[PK_AW-1:0];
                    wr_data <= src_reg + {16'd0, acc_idx} - DELAY;    // absolute sample number
                end

                // ------------- stage 1: low-pass
                v1 <= v0;
                if (v0) begin
                    xh[1] <= x_in;
                    for (i = 2; i <= 12; i = i + 1) xh[i] <= xh[i-1];
                    y1_d2 <= y1_d1; y1_d1 <= y1; lpf <= y1;
                end
                // ------------- stage 2: high-pass (all-pass delay minus 32-pt moving sum)
                v2 <= v1;
                if (v1) begin
                    uh[1] <= lpf;
                    for (i = 2; i <= 32; i = i + 1) uh[i] <= uh[i-1];
                    s <= s_n; hpf <= hp_n;
                end
                // ------------- stage 3: derivative + scaling
                v3 <= v2;
                if (v2) begin
                    wh[1] <= hpf;
                    for (i = 2; i <= 4; i = i + 1) wh[i] <= wh[i-1];
                    der <= d_n;
                end
                // ------------- stage 4: squaring
                v4 <= v3;
                if (v3) sq <= q_n;
                // ------------- stage 5: moving-window integration
                v5 <= v4;
                if (v4) begin
                    qh[1] <= sq;
                    for (i = 2; i <= 32; i = i + 1) qh[i] <= qh[i-1];
                    qsum <= qs_n; mwi <= qs_n >>> 5;
                end
                // ------------- stage 6: adaptive threshold peak detection
                if (v5) begin
                    n <= n + 1'b1;
                    if (n < LEARN) begin
                        learn_max <= lm_n;
                        if (n == LEARN - 1) begin spki <= lm_n >>> 1; npki <= lm_n >>> 3; end
                    end
                    // decision on pending peak / searchback (one accept per sample max)
                    if (!sb && pend) pend <= 0;
                    if (p_noi) begin
                        npki <= npki + ((pk_p - npki) >>> 3);
                        if (!cand_valid || pk_p > cand_amp) begin
                            cand_amp <= pk_p; cand_idx <= pki_p; cand_valid <= 1;
                        end
                    end
                    if (accept) begin
                        if (have_last) begin
                            rr_avg   <= rr_valid ? rr_avg + rr_step[15:0] : rr;
                            rr_valid <= 1;
                        end
                        last_idx <= acc_idx; have_last <= 1; spki <= spki_n; cand_valid <= 0;
                        if (npeaks[PK_AW]) ovf <= 1; else npeaks <= npeaks + 1'b1;
                    end
                    // local-maximum tracking on the MWI signal
                    if (rising) begin
                        if (m > cur_max) begin cur_max <= m; cur_idx <= n; end
                        else if (fall) begin
                            rising <= 0;
                            if (n >= LEARN) begin pend <= 1; pk_p <= cur_max; pki_p <= cur_idx; end
                        end
                    end else if (m > prev) begin
                        rising <= 1; cur_max <= m; cur_idx <= n;
                    end
                    prev <= m;
                    if (n == len_reg - 1) pipe_end <= 1;
                end
                // finished when the last sample has been processed and its peak (if any) written
                if (pipe_end && !wr_pend) begin busy <= 0; done <= 1; end
            end
        end
    end

    // ---------------------------------------------------------------- CPU read mux
    reg [31:0] reg_q;
    always @(posedge clk) begin
        case (addr[12:2])
            11'd1:  reg_q <= {28'd0, overrun, ovf, done, busy};
            11'd2:  reg_q <= src_reg;
            11'd3:  reg_q <= len_reg;
            11'd4:  reg_q <= npeaks;
            11'd5:  reg_q <= cycles;
            11'd6:  reg_q <= spki;
            11'd7:  reg_q <= npki;
            11'd8:  reg_q <= peak_base;
            11'd9:  reg_q <= ring_base;
            11'd10: reg_q <= ring_mask;
            11'd11: reg_q <= n_reads;
            11'd12: reg_q <= n_writes;
            11'd13: reg_q <= n_stalls;
            default: reg_q <= 32'd0;
        endcase
    end
    assign rdata    = reg_q;
    assign irq_done = done;
endmodule
