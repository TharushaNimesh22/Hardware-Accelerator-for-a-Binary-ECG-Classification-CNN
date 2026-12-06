// ============================================================================
// Simulation model of PORT B of the shared memory (128 KB = 32K x 32-bit),
// i.e. the port the accelerators use.  Defines the accelerator memory protocol:
//
//   accelerator (master)             shared memory port B (slave)
//   m_req   : request this cycle     m_gnt   : request accepted this cycle
//   m_we    : 1 = write, 0 = read    m_rdata : read data,  valid when m_rvalid = 1
//   m_addr  : WORD address [14:0]    m_rvalid: 1 cycle after a granted read
//   m_wdata : write data
//
// A request is transferred in a cycle where m_req && m_gnt.  Read data returns in
// the NEXT cycle (same as an M9K block RAM).  m_gnt may be low (arbiter busy with
// the Pan-Tompkins accelerator); the master must then hold its request.
// STALL_PCT > 0 randomly withholds the grant to test that behaviour.
// The model also counts every transfer (reads / writes).
// ============================================================================
module shm_port_model #(
    parameter INIT_FILE = "cnn/sim/data/shm.hex",
    parameter STALL_PCT = 0,            // 0..99: % of cycles without grant
    parameter SEED      = 1
)(
    input             clk,
    input             m_req,
    input             m_we,
    input      [14:0] m_addr,
    input      [31:0] m_wdata,
    output            m_gnt,
    output reg [31:0] m_rdata,
    output reg        m_rvalid
);
    reg [31:0] mem [0:32767];
    integer    reads = 0, writes = 0;
    integer    seed = SEED;
    reg        stall = 0;
    initial $readmemh(INIT_FILE, mem);

    assign m_gnt = !stall;

    always @(posedge clk) begin
        stall    <= (STALL_PCT > 0) ? (($random(seed) & 32'h7fffffff) % 100) < STALL_PCT : 1'b0;
        m_rvalid <= 1'b0;
        if (m_req && m_gnt) begin
            if (m_we) begin mem[m_addr] <= m_wdata; writes = writes + 1; end
            else      begin m_rdata <= mem[m_addr]; m_rvalid <= 1'b1; reads = reads + 1; end
        end
    end
endmodule
