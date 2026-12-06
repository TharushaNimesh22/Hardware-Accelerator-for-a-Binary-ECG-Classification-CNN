// ============================================================================
// Shared-memory PORT-B arbiter (step 5.2)
//   Two port-B masters share port B of the shared memory:
//     M0 = Pan-Tompkins accelerator  (fixed PRIORITY: it streams samples)
//     M1 = CNN accelerator           (connected in step 5.3; tie off until then)
//   Protocol of every master (cnn/rtl/shm_port_model.v):
//     m_req/m_we/m_addr/m_wdata -> m_gnt (same cycle) -> m_rvalid + m_rdata (next cycle)
//   One transfer per clock. The grant is combinational; the read data of port B is shared,
//   and m_rvalid goes back only to the master that issued the read (1-cycle owner register).
// ============================================================================
module shm_arbiter (
    input             clk,
    input             rst,
    // master 0 (priority)
    input             m0_req, m0_we,
    input      [14:0] m0_addr,
    input      [31:0] m0_wdata,
    output            m0_gnt,
    output     [31:0] m0_rdata,
    output reg        m0_rvalid,
    // master 1
    input             m1_req, m1_we,
    input      [14:0] m1_addr,
    input      [31:0] m1_wdata,
    output            m1_gnt,
    output     [31:0] m1_rdata,
    output reg        m1_rvalid,
    // shared memory port B (read data 1 cycle after the address)
    output     [14:0] pb_addr,
    output            pb_we,
    output     [31:0] pb_wdata,
    input      [31:0] pb_q,
    // statistics
    output reg [31:0] conflicts            // cycles where both masters requested
);
    assign m0_gnt   = m0_req;
    assign m1_gnt   = m1_req && !m0_req;
    assign pb_addr  = m0_req ? m0_addr  : m1_addr;
    assign pb_we    = m0_req ? m0_we    : (m1_req && m1_we);
    assign pb_wdata = m0_req ? m0_wdata : m1_wdata;
    assign m0_rdata = pb_q;
    assign m1_rdata = pb_q;

    always @(posedge clk) begin
        if (rst) begin m0_rvalid <= 0; m1_rvalid <= 0; conflicts <= 0; end
        else begin
            m0_rvalid <= m0_gnt && !m0_we;
            m1_rvalid <= m1_gnt && !m1_we;
            if (m0_req && m1_req) conflicts <= conflicts + 1;
        end
    end
endmodule
