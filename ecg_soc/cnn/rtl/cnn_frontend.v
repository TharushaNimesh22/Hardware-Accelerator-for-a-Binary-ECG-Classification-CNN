// ============================================================================
// CNN accelerator front end                              (step 3.2)
//
// Talks to the single shared memory through port B (protocol: shm_port_model.v)
// and prepares everything the convolution engine needs:
//
//  cmd_load : LOAD_WEIGHTS  - copy the weight block (master copy in shared memory)
//             into the local parameter memory, ONCE.  Checks the magic word and
//             keeps the header constants (input / RR quantisation) in registers.
//  cmd_beat : one beat      - read the descriptor (n_R + 4 RR values, 5 words),
//             read the 128-sample window from the ECG ring buffer (64 or 65 words,
//             each word read once, 2 samples per word, wrap-around by mask),
//             compute the mean on the fly, then quantise:
//               q0[i]  = requant(x[i] - (sum >> 7), in_M, in_sh)        i = 0..127
//               qrr[j] = requant(rr[j] - rr_mu[j], rr_M[j], rr_sh[j])  j = 0..3
//             q0 / qrr are streamed out (one value per clock) to the activation buffer.
//
// Local parameter memory: true dual port.  Port A is written by LOAD_WEIGHTS and later
// read by the engine (weights); port B is read by the engine (bias / M / shift).
// Counters: shared-memory reads and grant-stall cycles of the current command.
// ============================================================================
module cnn_frontend #(
    parameter PMEM_WORDS = 5632                 // size of the weight-block region (22 KB)
)(
    input             clk,
    input             rst,
    // ---- commands
    input             cmd_load,                 // pulse: LOAD_WEIGHTS
    input             cmd_beat,                 // pulse: process the descriptor at desc_addr
    input      [14:0] wblk_addr,
    input      [14:0] desc_addr,
    input      [14:0] ring_base,
    input      [14:0] ring_mask,
    output reg        busy,
    output reg        done,                     // 1-clock pulse when a command finishes
    output reg        weights_valid,
    output reg        err_magic,
    // ---- shared-memory port B (master, read only in the front end)
    output            m_req,
    output            m_we,
    output     [14:0] m_addr,
    output     [31:0] m_wdata,
    input             m_gnt,
    input      [31:0] m_rdata,
    input             m_rvalid,
    // ---- quantised outputs (to the activation buffer)
    output reg        q0_we,
    output reg [6:0]  q0_addr,
    output reg [7:0]  q0_data,
    output reg        qrr_we,
    output reg [1:0]  qrr_idx,
    output reg [7:0]  qrr_data,
    // ---- local parameter memory, read ports for the engine
    input      [12:0] pm_addr_a,
    output reg [31:0] pm_q_a,
    input      [12:0] pm_addr_b,
    output reg [31:0] pm_q_b,
    // ---- per-command counters
    output reg [31:0] cnt_reads,
    output reg [31:0] cnt_stalls
);
    localparam MAGIC = 32'h314E4E43;
    localparam S_IDLE = 3'd0, S_LOAD = 3'd1, S_FETCH = 3'd2, S_WIN = 3'd3, S_QUANT = 3'd4;
    reg [2:0] state;

    // ------------------------------------------------------------------ header constants
    reg [15:0] in_m;   reg [5:0] in_sh;
    reg signed [31:0] rr_mu [0:3];
    reg [15:0] rr_m [0:3];
    reg [5:0]  rr_sh [0:3];

    // ------------------------------------------------------------------ memory issue / receive
    reg  [15:0] iss_cnt, rcv_cnt, lim;          // words issued, received, to transfer
    reg         have_total, abort;
    reg  [14:0] base_addr;                      // phase base address
    reg  [14:0] wa0;                            // first window word index (ring offset)
    reg  [30:0] wa0_full;                       // first window word index (unmasked)

    wire issuing = (state == S_LOAD || state == S_FETCH || state == S_WIN) && !abort && (iss_cnt < lim);
    assign m_req   = issuing;
    assign m_we    = 1'b0;
    assign m_wdata = 32'd0;
    assign m_addr  = (state == S_WIN) ? (ring_base + ((wa0 + iss_cnt[14:0]) & ring_mask))
                                      : (base_addr + iss_cnt[14:0]);

    // ------------------------------------------------------------------ local parameter memory
    // True dual-port RAM (one M9K copy): port A = load writes / engine weight reads
    // (never at the same time, so they share one address), port B = engine param reads.
    reg [31:0] pmem [0:PMEM_WORDS-1];
    wire        pm_we  = (state == S_LOAD) && m_rvalid && !abort;
    wire [12:0] pa     = (state == S_LOAD) ? rcv_cnt[12:0] : pm_addr_a;
    always @(posedge clk) begin                 // port A
        if (pm_we) pmem[pa] <= m_rdata;
        pm_q_a <= pmem[pa];
    end
    always @(posedge clk) pm_q_b <= pmem[pm_addr_b];   // port B: engine (read)

    // ------------------------------------------------------------------ beat registers
    reg  [31:0] n_r;
    reg  signed [31:0] rr [0:3];
    reg  [31:0] s0, s1;                         // window = samples s0 .. s1
    reg  signed [31:0] sum;
    reg  [31:0] wbuf [0:64];                    // raw window words (64 or 65)
    reg  [31:0] wbuf_q;

    // window receive: samples in the arriving word
    wire [31:0] w_n_lo = {wa0_full + rcv_cnt, 1'b0};          // sample number of the low half
    wire        lo_in  = (w_n_lo >= s0) && (w_n_lo <= s1);
    wire        hi_in  = (w_n_lo + 1 >= s0) && (w_n_lo + 1 <= s1);
    wire signed [15:0] smp_lo = m_rdata[15:0];
    wire signed [15:0] smp_hi = m_rdata[31:16];

    // ------------------------------------------------------------------ quantisation pipeline
    reg  [7:0]  qi;                             // 0..131 input index (128 samples + 4 RR)
    reg         st1_v;   reg [7:0] st1_idx;     // stage 1: window word read
    reg  [7:0]  rq_idx1, rq_idx2, rq_idx3;      // index travelling with the requant pipeline
    wire [7:0]  qi_rel  = qi + s0[0];           // sample position relative to the first word
    wire signed [31:0] mean = sum >>> 7;
    wire [7:0]  st1_rel = st1_idx + s0[0];
    wire signed [15:0] st1_smp = st1_rel[0] ? wbuf_q[31:16] : wbuf_q[15:0];

    reg                rq_v;
    reg  signed [31:0] rq_acc;
    reg  [15:0]        rq_m;
    reg  [5:0]         rq_sh;
    wire               rq_ov;
    wire signed [15:0] rq_y;
    requant u_rq (.clk(clk), .in_valid(rq_v), .acc(rq_acc), .m(rq_m), .sh(rq_sh), .mode(2'd1),
                  .out_valid(rq_ov), .y(rq_y));

    always @(posedge clk) wbuf_q <= wbuf[qi_rel[7:1]];

    integer i;
    always @(posedge clk) begin
        done <= 1'b0; q0_we <= 1'b0; qrr_we <= 1'b0; rq_v <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; weights_valid <= 1'b0; err_magic <= 1'b0;
            cnt_reads <= 0; cnt_stalls <= 0; st1_v <= 1'b0;
        end else begin
            // ---- counters (every phase that talks to the shared memory)
            if (m_req && m_gnt)  begin iss_cnt <= iss_cnt + 1'b1; cnt_reads <= cnt_reads + 1; end
            if (m_req && !m_gnt) cnt_stalls <= cnt_stalls + 1;

            case (state)
            // ----------------------------------------------------------------
            S_IDLE: begin
                iss_cnt <= 0; rcv_cnt <= 0; abort <= 1'b0;
                if (cmd_load) begin
                    state <= S_LOAD; busy <= 1'b1; base_addr <= wblk_addr; lim <= 16'd16;
                    have_total <= 1'b0; weights_valid <= 1'b0; err_magic <= 1'b0;
                    cnt_reads <= 0; cnt_stalls <= 0;
                end else if (cmd_beat) begin
                    state <= S_FETCH; busy <= 1'b1; base_addr <= desc_addr; lim <= 16'd5;
                    cnt_reads <= 0; cnt_stalls <= 0;
                end
            end
            // ---------------------------------------------------------------- weight block
            S_LOAD: begin
                if (m_rvalid) begin
                    rcv_cnt <= rcv_cnt + 1'b1;
                    case (rcv_cnt)
                        16'd0:  if (m_rdata != MAGIC) begin abort <= 1'b1; err_magic <= 1'b1; end
                        16'd2:  begin
                                    if (m_rdata < 16 || m_rdata > PMEM_WORDS) begin abort <= 1'b1; err_magic <= 1'b1; end
                                    else begin lim <= m_rdata[15:0]; have_total <= 1'b1; end
                                end
                        16'd3:  begin in_m <= m_rdata[15:0]; in_sh <= m_rdata[21:16]; end
                        16'd4, 16'd5, 16'd6, 16'd7:   rr_mu[rcv_cnt - 4] <= m_rdata;
                        16'd8, 16'd9, 16'd10, 16'd11: begin rr_m[rcv_cnt - 8] <= m_rdata[15:0];
                                                            rr_sh[rcv_cnt - 8] <= m_rdata[21:16]; end
                        default: ;
                    endcase
                end
                if (abort && rcv_cnt == iss_cnt && !(m_req && m_gnt)) begin
                    state <= S_IDLE; busy <= 1'b0; done <= 1'b1;
                end else if (have_total && rcv_cnt == lim) begin
                    state <= S_IDLE; busy <= 1'b0; done <= 1'b1; weights_valid <= 1'b1;
                end
            end
            // ---------------------------------------------------------------- descriptor
            S_FETCH: begin
                if (m_rvalid) begin
                    rcv_cnt <= rcv_cnt + 1'b1;
                    if (rcv_cnt == 0) n_r <= m_rdata;
                    else              rr[rcv_cnt - 1] <= m_rdata;
                end
                if (rcv_cnt == 5) begin
                    s0       <= n_r - 32'd48;
                    s1       <= n_r + 32'd79;
                    wa0_full <= (n_r - 32'd48) >> 1;
                    wa0      <= ((n_r - 32'd48) >> 1);
                    lim      <= ((n_r + 32'd79) >> 1) - ((n_r - 32'd48) >> 1) + 1;   // 64 or 65 words
                    iss_cnt  <= 0; rcv_cnt <= 0; sum <= 0;
                    state    <= S_WIN;
                end
            end
            // ---------------------------------------------------------------- window
            S_WIN: begin
                if (m_rvalid) begin
                    rcv_cnt <= rcv_cnt + 1'b1;
                    wbuf[rcv_cnt[6:0]] <= m_rdata;
                    sum <= sum + (lo_in ? {{16{smp_lo[15]}}, smp_lo} : 32'sd0)
                               + (hi_in ? {{16{smp_hi[15]}}, smp_hi} : 32'sd0);
                end
                if (rcv_cnt == lim && rcv_cnt != 0) begin
                    state <= S_QUANT; qi <= 0;
                end
            end
            // ---------------------------------------------------------------- quantisation
            S_QUANT: begin
                // stage 0: request window word (wbuf_q valid next clock)
                st1_v   <= (qi < 8'd132);
                st1_idx <= qi;
                if (qi < 8'd132) qi <= qi + 1'b1;
                // stage 1: build the requant input
                if (st1_v) begin
                    rq_v <= 1'b1;
                    if (st1_idx < 8'd128) begin
                        rq_acc <= {{16{st1_smp[15]}}, st1_smp} - mean;
                        rq_m <= in_m; rq_sh <= in_sh;
                    end else begin
                        rq_acc <= rr[st1_idx - 128] - rr_mu[st1_idx - 128];
                        rq_m <= rr_m[st1_idx - 128]; rq_sh <= rr_sh[st1_idx - 128];
                    end
                end
                rq_idx1 <= st1_idx;  rq_idx2 <= rq_idx1;  rq_idx3 <= rq_idx2;
                // requant output (2 clocks later)
                if (rq_ov) begin
                    if (rq_idx3 < 8'd128) begin q0_we <= 1'b1;  q0_addr <= rq_idx3[6:0];  q0_data <= rq_y[7:0]; end
                    else                  begin qrr_we <= 1'b1; qrr_idx <= rq_idx3[1:0];  qrr_data <= rq_y[7:0]; end
                    if (rq_idx3 == 8'd131) begin state <= S_IDLE; busy <= 1'b0; done <= 1'b1; end
                end
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
