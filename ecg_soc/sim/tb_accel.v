`timescale 1ns/1ps
// Stand-alone accelerator test: loads data/ecg.hex, runs the accelerator,
// prints detected peaks (compare against data/expected_peaks.txt)
module tb_accel;
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;
    reg [31:0] ecg_mem [0:16383];
    wire [13:0] ecg_addr; reg [31:0] ecg_q;
    always @(posedge clk) ecg_q <= ecg_mem[ecg_addr];
    reg sel = 0, we = 0; reg [12:0] addr = 0; reg [31:0] wdata = 0; wire [31:0] rdata;
    pan_tompkins_accel dut(.clk(clk), .rst(rst), .sel(sel), .we(we), .addr(addr), .wdata(wdata),
                           .rdata(rdata), .ecg_addr(ecg_addr), .ecg_q(ecg_q), .irq_done());
    task wr(input [12:0] a, input [31:0] d); begin
        @(negedge clk); sel = 1; we = 1; addr = a; wdata = d; @(negedge clk); sel = 0; we = 0; end endtask
    task rd(input [12:0] a, output [31:0] d); begin
        @(negedge clk); sel = 1; we = 0; addr = a; @(negedge clk); sel = 0; d = rdata; end endtask
    reg [31:0] v, np; integer i, f;
    initial begin
        $readmemh("data/ecg.hex", ecg_mem);
        repeat (4) @(posedge clk); rst = 0;
        wr(13'h008, 1); wr(13'h00C, ecg_mem[0]); wr(13'h000, 1);
        v = 1; while (v[0]) rd(13'h004, v);
        rd(13'h010, np); rd(13'h014, v);
        $display("samples=%0d peaks=%0d cycles=%0d", ecg_mem[0], np, v);
        f = $fopen("sim/hw_peaks.txt", "w");
        for (i = 0; i < np; i = i + 1) begin rd(13'h1000 + 4*i, v); $fdisplay(f, "%0d", v); end
        $fclose(f); $finish;
    end
endmodule
