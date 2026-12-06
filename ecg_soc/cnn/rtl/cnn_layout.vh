// ============================================================================
// CNN accelerator: layer table and local-memory layout for P weight lanes   (step 4.1)
// `include inside a module that has  parameter P  (1, 2, 4, 8, 16).
//
// Weight block in SHARED memory (unchanged, word offsets, see interface_spec.md):
//   per layer: params at POFS (2 words per output channel: bias, M | sh<<16),
//              weights at WOFS (int8, row-major [co][ci][kk], 4 per word)
// LOCAL memories after LOAD_WEIGHTS:
//   param RAM (32 bit): params of all layers packed, layer L starts at PB_L (2 words / channel)
//   P weight lanes (8 bit): lane j holds the rows of output channels co = j, j+P, j+2P, ...
//     lane address = LB_L + (co / P) * CK_L + (ci * k + kk)       CK_L = cin * k of the layer
//     -> one lane address gives the weights of P consecutive output channels (one per lane)
// ============================================================================
localparam integer L1_CO = 8,  L1_CK = 7;      // conv1  1 -> 8,  k 7
localparam integer L2_CO = 16, L2_CK = 40;     // conv2  8 -> 16, k 5
localparam integer L3_CO = 32, L3_CK = 80;     // conv3 16 -> 32, k 5
localparam integer L4_CO = 32, L4_CK = 516;    // fc1  516 -> 32
localparam integer L5_CO = 2,  L5_CK = 32;     // fc2   32 -> 2
// output-channel groups per layer
localparam integer L1_G = (L1_CO + P - 1) / P;
localparam integer L2_G = (L2_CO + P - 1) / P;
localparam integer L3_G = (L3_CO + P - 1) / P;
localparam integer L4_G = (L4_CO + P - 1) / P;
localparam integer L5_G = (L5_CO + P - 1) / P;
// lane base address of each layer, lane depth
localparam integer LB1 = 0;
localparam integer LB2 = LB1 + L1_G * L1_CK;
localparam integer LB3 = LB2 + L2_G * L2_CK;
localparam integer LB4 = LB3 + L3_G * L3_CK;
localparam integer LB5 = LB4 + L4_G * L4_CK;
localparam integer LANE_DEPTH = LB5 + L5_G * L5_CK;
// weight-block word offsets in shared memory (fixed format)
localparam integer POFS1 = 16,   WOFS1 = 32;
localparam integer POFS2 = 46,   WOFS2 = 78;
localparam integer POFS3 = 238,  WOFS3 = 302;
localparam integer POFS4 = 942,  WOFS4 = 1006;
localparam integer POFS5 = 5134, WOFS5 = 5138;
localparam integer WB_WORDS = 5154;
// param RAM base of each layer (2 words per output channel)
localparam integer PB1 = 0;
localparam integer PB2 = PB1 + 2 * L1_CO;      // 16
localparam integer PB3 = PB2 + 2 * L2_CO;      // 48
localparam integer PB4 = PB3 + 2 * L3_CO;      // 112
localparam integer PB5 = PB4 + 2 * L4_CO;      // 176
localparam integer PWORDS = PB5 + 2 * L5_CO;   // 180
