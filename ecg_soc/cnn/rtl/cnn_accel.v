// ============================================================================
// CNN beat-classifier accelerator - top level                     (step 3.6)
//
// Connects: front end (weight load, descriptor, ring window, quantisation),
// convolution engine (conv1-3), FC engine (fc1, fc2), two ping-pong activation
// buffers, a per-beat sequencer, the CPU registers and performance counters.
// Interface: cnn/docs/interface_spec.md
//
// Commands (CTRL register):
//   LOAD_WEIGHTS : copy the weight block from shared memory into the local memory, once
//   RUN_BATCH    : for each of DESC_COUNT descriptors:
//                    front end -> conv1 -> conv2 -> conv3 -> fc1 -> fc2 -> argmax
//                    -> write logits, cycles, status (DONE | class) into the descriptor
//                  The CPU is free while the batch runs.
//
// Activation buffers (int8, local, never in shared memory):
//                 buffer A                  buffer B
//   front end   q0      -> A[0..127]       qrr -> B[512..515]
//   conv1       reads A                    writes p1 -> B[0..511]
//   conv2       writes p2 -> A[0..511]     reads B
//   conv3       reads A                    writes p3 -> B[0..511]   (qrr stays at 512..515)
//   fc1         writes A[0..31]            reads B[0..515]           (no concatenation copy)
//   fc2         reads A[0..31]             -> logits (registers) -> argmax
// ============================================================================
module cnn_accel (
    input             clk,
    input             rst,
    // ---- CPU register interface (1-clock read latency)
    input             s_sel,
    input             s_we,
    input      [5:0]  s_addr,         // byte offset
    input      [31:0] s_wdata,
    output reg [31:0] s_rdata,
    output            irq_done,       // level: last command finished
    // ---- shared memory, port B (master)
    output            m_req,
    output            m_we,
    output     [14:0] m_addr,
    output     [31:0] m_wdata,
    input             m_gnt,
    input      [31:0] m_rdata,
    input             m_rvalid
);
    // ------------------------------------------------------------------ registers
    reg  [14:0] r_wblk, r_desc, r_ring_base, r_ring_mask;
    reg  [15:0] r_count;
    reg         st_busy, st_done, st_err;
    reg  [31:0] c_cycles, c_reads, c_writes, c_macs, c_stalls;
    wire        fe_wvalid, fe_err;

    wire cmd_wr      = s_sel && s_we && (s_addr == 6'h00) && !st_busy;
    wire cmd_load_w  = cmd_wr && s_wdata[0];
    wire cmd_batch_w = cmd_wr && s_wdata[1] && !s_wdata[0];

    always @(posedge clk) begin
        if (rst) begin
            r_wblk <= 15'h3000; r_desc <= 15'h4600; r_ring_base <= 15'h6000; r_ring_mask <= 15'h1FFF; r_count <= 0;
        end else if (s_sel && s_we) begin
            case (s_addr)
                6'h08: r_wblk      <= s_wdata[14:0];
                6'h0C: r_desc      <= s_wdata[14:0];
                6'h10: r_count     <= s_wdata[15:0];
                6'h14: r_ring_base <= s_wdata[14:0];
                6'h18: r_ring_mask <= s_wdata[14:0];
                default: ;
            endcase
        end
    end
    always @(posedge clk) begin
        case (s_addr)
            6'h04: s_rdata <= {28'd0, st_err | fe_err, fe_wvalid, st_done, st_busy};
            6'h08: s_rdata <= r_wblk;
            6'h0C: s_rdata <= r_desc;
            6'h10: s_rdata <= r_count;
            6'h14: s_rdata <= r_ring_base;
            6'h18: s_rdata <= r_ring_mask;
            6'h20: s_rdata <= c_cycles;
            6'h24: s_rdata <= c_reads;
            6'h28: s_rdata <= c_writes;
            6'h2C: s_rdata <= c_macs;
            6'h30: s_rdata <= c_stalls;
            default: s_rdata <= 32'd0;
        endcase
    end
    assign irq_done = st_done;

    // ------------------------------------------------------------------ sequencer state
    localparam T_IDLE = 4'd0, T_LOAD = 4'd1, T_BEAT = 4'd2, T_FE = 4'd3, T_CONV = 4'd4,
               T_FC = 4'd5, T_WR = 4'd6, T_NEXT = 4'd7;
    reg  [3:0]  tstate;
    reg  [2:0]  layer;                // 1..3 conv, 4..5 fc
    reg  [15:0] d;                    // descriptor index
    reg  [14:0] d_addr;               // word address of the current descriptor
    reg  [31:0] beat_cyc;
    reg  [1:0]  wr_n;                 // result word being written (0..2)
    reg  signed [15:0] logit0, logit1;

    // ------------------------------------------------------------------ front end
    reg         fe_cmd_load, fe_cmd_beat;
    wire        fe_busy, fe_done, fe_m_req, fe_m_we;
    wire [14:0] fe_m_addr;
    wire [31:0] fe_m_wdata, fe_reads, fe_stalls;
    wire        q0_we, qrr_we;
    wire [6:0]  q0_addr;
    wire [1:0]  qrr_idx;
    wire [7:0]  q0_data, qrr_data;
    wire [12:0] pm_addr_a, pm_addr_b;
    wire [31:0] pm_q_a, pm_q_b;
    cnn_frontend u_fe (.clk(clk), .rst(rst), .cmd_load(fe_cmd_load), .cmd_beat(fe_cmd_beat),
        .wblk_addr(r_wblk), .desc_addr(d_addr), .ring_base(r_ring_base), .ring_mask(r_ring_mask),
        .busy(fe_busy), .done(fe_done), .weights_valid(fe_wvalid), .err_magic(fe_err),
        .m_req(fe_m_req), .m_we(fe_m_we), .m_addr(fe_m_addr), .m_wdata(fe_m_wdata), .m_gnt(m_gnt),
        .m_rdata(m_rdata), .m_rvalid(m_rvalid),
        .q0_we(q0_we), .q0_addr(q0_addr), .q0_data(q0_data), .qrr_we(qrr_we), .qrr_idx(qrr_idx), .qrr_data(qrr_data),
        .pm_addr_a(pm_addr_a), .pm_q_a(pm_q_a), .pm_addr_b(pm_addr_b), .pm_q_b(pm_q_b),
        .cnt_reads(fe_reads), .cnt_stalls(fe_stalls));

    // ------------------------------------------------------------------ convolution engine (conv1-3)
    reg         cv_start;
    wire        cv_busy, cv_done, cv_out_we;
    wire [12:0] cv_pa, cv_pb;
    wire [9:0]  cv_in_addr, cv_out_addr;
    wire [7:0]  cv_out_data;
    wire [31:0] cv_macs;
    reg  [7:0]  cv_in_q;
    wire [5:0]  cv_cin  = (layer == 3'd1) ? 6'd1   : (layer == 3'd2) ? 6'd8  : 6'd16;
    wire [5:0]  cv_cout = (layer == 3'd1) ? 6'd8   : (layer == 3'd2) ? 6'd16 : 6'd32;
    wire [3:0]  cv_k    = (layer == 3'd1) ? 4'd7   : 4'd5;
    wire [7:0]  cv_len  = (layer == 3'd1) ? 8'd128 : (layer == 3'd2) ? 8'd64 : 8'd32;
    wire [2:0]  cv_pad  = (layer == 3'd1) ? 3'd3   : 3'd2;
    wire [12:0] cv_pofs = (layer == 3'd1) ? 13'd16 : (layer == 3'd2) ? 13'd46 : 13'd238;
    wire [12:0] cv_wofs = (layer == 3'd1) ? 13'd32 : (layer == 3'd2) ? 13'd78 : 13'd302;
    cnn_conv u_conv (.clk(clk), .rst(rst), .start(cv_start), .cin(cv_cin), .cout(cv_cout), .k(cv_k),
        .len(cv_len), .pad(cv_pad), .pofs(cv_pofs), .wofs(cv_wofs), .busy(cv_busy), .done(cv_done),
        .pm_addr_a(cv_pa), .pm_q_a(pm_q_a), .pm_addr_b(cv_pb), .pm_q_b(pm_q_b),
        .in_addr(cv_in_addr), .in_q(cv_in_q), .out_we(cv_out_we), .out_addr(cv_out_addr),
        .out_data(cv_out_data), .cnt_macs(cv_macs));

    // ------------------------------------------------------------------ FC engine (fc1, fc2)
    reg         fc_start;
    wire        fc_busy, fc_done, fc_out_we;
    wire [12:0] fc_pa, fc_pb;
    wire [9:0]  fc_in_addr;
    wire [5:0]  fc_out_addr;
    wire [15:0] fc_out_data;
    wire [31:0] fc_macs;
    reg  [7:0]  fc_in_q;
    wire        is_fc1  = (layer == 3'd4);
    cnn_fc u_fc (.clk(clk), .rst(rst), .start(fc_start), .cin(is_fc1 ? 10'd516 : 10'd32),
        .cout(is_fc1 ? 6'd32 : 6'd2), .mode(is_fc1 ? 2'd0 : 2'd2),
        .pofs(is_fc1 ? 13'd942 : 13'd5134), .wofs(is_fc1 ? 13'd1006 : 13'd5138), .busy(fc_busy), .done(fc_done),
        .pm_addr_a(fc_pa), .pm_q_a(pm_q_a), .pm_addr_b(fc_pb), .pm_q_b(pm_q_b),
        .in_addr(fc_in_addr), .in_q(fc_in_q), .out_we(fc_out_we), .out_addr(fc_out_addr),
        .out_data(fc_out_data), .cnt_macs(fc_macs));

    // local parameter memory: read by the engine that is running
    wire use_fc = (tstate == T_FC);
    assign pm_addr_a = use_fc ? fc_pa : cv_pa;
    assign pm_addr_b = use_fc ? fc_pb : cv_pb;

    // ------------------------------------------------------------------ activation buffers A and B
    reg  [7:0] buf_a [0:1023];
    reg  [7:0] buf_b [0:1023];
    reg  [7:0] qa, qb;
    // reads: conv1/conv3/fc2 read A, conv2/fc1 read B
    wire [9:0] ra_a = use_fc ? fc_in_addr : cv_in_addr;
    wire [9:0] ra_b = use_fc ? fc_in_addr : cv_in_addr;
    always @(posedge clk) begin qa <= buf_a[ra_a]; qb <= buf_b[ra_b]; end
    always @(*) begin
        cv_in_q = (layer == 3'd2) ? qb : qa;
        fc_in_q = is_fc1 ? qb : qa;
    end
    // writes
    wire       wa_en   = q0_we || (cv_out_we && layer == 3'd2) || (fc_out_we && is_fc1);
    wire [9:0] wa_addr = q0_we ? {3'd0, q0_addr} : (cv_out_we ? cv_out_addr : {4'd0, fc_out_addr});
    wire [7:0] wa_data = q0_we ? q0_data : (cv_out_we ? cv_out_data : fc_out_data[7:0]);
    wire       wb_en   = qrr_we || (cv_out_we && layer != 3'd2);
    wire [9:0] wb_addr = qrr_we ? {8'd128, qrr_idx} : cv_out_addr;     // qrr -> 512 + idx
    wire [7:0] wb_data = qrr_we ? qrr_data : cv_out_data;
    always @(posedge clk) begin
        if (wa_en) buf_a[wa_addr] <= wa_data;
        if (wb_en) buf_b[wb_addr] <= wb_data;
    end

    // ------------------------------------------------------------------ result write-back (shared memory)
    wire        wr_active = (tstate == T_WR);
    wire [31:0] cls_word  = {1'b1, 30'd0, (logit1 > logit0)};          // DONE | class (argmax)
    wire [31:0] wr_data   = (wr_n == 2'd0) ? {logit1, logit0} : (wr_n == 2'd1) ? beat_cyc : cls_word;
    assign m_req   = wr_active ? 1'b1 : fe_m_req;
    assign m_we    = wr_active;
    assign m_addr  = wr_active ? (d_addr + 15'd5 + wr_n) : fe_m_addr;   // words 5, 6, 7 (status last)
    assign m_wdata = wr_data;

    // ------------------------------------------------------------------ sequencer
    always @(posedge clk) begin
        fe_cmd_load <= 1'b0; fe_cmd_beat <= 1'b0; cv_start <= 1'b0; fc_start <= 1'b0;
        if (rst) begin
            tstate <= T_IDLE; st_busy <= 1'b0; st_done <= 1'b0; st_err <= 1'b0;
            c_cycles <= 0; c_reads <= 0; c_writes <= 0; c_macs <= 0; c_stalls <= 0; layer <= 3'd1;
        end else begin
            // ---- counters for the running command
            if (st_busy) c_cycles <= c_cycles + 1;
            if (m_req && m_gnt && !m_we) c_reads  <= c_reads + 1;
            if (m_req && m_gnt &&  m_we) c_writes <= c_writes + 1;
            if (m_req && !m_gnt)         c_stalls <= c_stalls + 1;
            beat_cyc <= beat_cyc + 1;
            if (cv_done) c_macs <= c_macs + cv_macs;
            if (fc_done) c_macs <= c_macs + fc_macs;

            case (tstate)
            T_IDLE: begin
                if (cmd_load_w || cmd_batch_w) begin
                    st_busy <= 1'b1; st_done <= 1'b0; st_err <= 1'b0;
                    c_cycles <= 0; c_reads <= 0; c_writes <= 0; c_macs <= 0; c_stalls <= 0;
                end
                if (cmd_load_w) begin fe_cmd_load <= 1'b1; tstate <= T_LOAD; end
                else if (cmd_batch_w) begin
                    if (!fe_wvalid) begin st_err <= 1'b1; st_busy <= 1'b0; st_done <= 1'b1; end   // no weights
                    else if (r_count == 0) begin st_busy <= 1'b0; st_done <= 1'b1; end
                    else begin d <= 0; d_addr <= r_desc; tstate <= T_BEAT; end
                end
            end
            T_LOAD: if (fe_done) begin tstate <= T_IDLE; st_busy <= 1'b0; st_done <= 1'b1; end
            // ---------------- one beat
            T_BEAT: begin fe_cmd_beat <= 1'b1; beat_cyc <= 0; tstate <= T_FE; end
            T_FE:   if (fe_done) begin layer <= 3'd1; cv_start <= 1'b1; tstate <= T_CONV; end
            T_CONV: if (cv_done) begin
                        if (layer == 3'd3) begin layer <= 3'd4; fc_start <= 1'b1; tstate <= T_FC; end
                        else begin layer <= layer + 1'b1; cv_start <= 1'b1; end
                    end
            T_FC:   begin
                        if (fc_out_we && !is_fc1) begin                 // fc2 logits
                            if (fc_out_addr == 6'd0) logit0 <= fc_out_data; else logit1 <= fc_out_data;
                        end
                        if (fc_done) begin
                            if (is_fc1) begin layer <= 3'd5; fc_start <= 1'b1; end
                            else begin wr_n <= 2'd0; tstate <= T_WR; end
                        end
                    end
            // ---------------- write logits, cycles, status (status LAST), hold each until granted
            T_WR:   if (m_gnt) begin
                        if (wr_n == 2'd2) tstate <= T_NEXT; else wr_n <= wr_n + 1'b1;
                    end
            T_NEXT: if (d == r_count - 1) begin tstate <= T_IDLE; st_busy <= 1'b0; st_done <= 1'b1; end
                    else begin d <= d + 1'b1; d_addr <= d_addr + 15'd8; tstate <= T_BEAT; end
            default: tstate <= T_IDLE;
            endcase
        end
    end
endmodule
