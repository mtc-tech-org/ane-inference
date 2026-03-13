// ane_compiler.h — ANE kernel compilation with dynamic dimensions
#pragma once
#include "model_config.h"

// Define globals
Class g_D, g_I, g_AR, g_AIO;
mach_timebase_info_data_t g_tb;
int g_compile_count = 0;

void ane_init(void) {
    static bool initialized = false;
    if (initialized) return;
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_D  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_I  = NSClassFromString(@"_ANEInMemoryModel");
    g_AR = NSClassFromString(@"_ANERequest");
    g_AIO= NSClassFromString(@"_ANEIOSurfaceObject");
    initialized = true;
}

double tb_ms(uint64_t t) {
    return (double)t * g_tb.numer / g_tb.denom / 1e6;
}

// Build FP16 weight blob with header (same as ane_mil_gen.h but extracted)
static NSData *build_blob(const float *weights_f32, int out_ch, int in_ch) {
    NSUInteger wsize = (NSUInteger)out_ch * in_ch * 2; // FP16
    NSUInteger total = 64 + 64 + wsize; // global header + chunk header + data
    uint8_t *buf = (uint8_t*)calloc(total, 1);
    buf[0] = 0x01; buf[4] = 0x02;
    uint8_t *chunk = buf + 64;
    chunk[0] = 0xEF; chunk[1] = 0xBE; chunk[2] = 0xAD; chunk[3] = 0xDE;
    chunk[4] = 0x01;
    *(uint32_t*)(chunk + 8) = (uint32_t)wsize;
    *(uint32_t*)(chunk + 16) = 128;
    _Float16 *fp16 = (_Float16*)(buf + 128);
    for (NSUInteger i = 0; i < (NSUInteger)out_ch * in_ch; i++)
        fp16[i] = (_Float16)weights_f32[i];
    return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

// Generate causal attention mask blob
static NSData *get_mask_blob(int seq_len, int heads) {
    int score_ch = heads * seq_len;
    NSUInteger sz = score_ch * seq_len * 2;  // FP16
    NSUInteger total = 64 + 64 + sz;
    uint8_t *buf = (uint8_t*)calloc(total, 1);
    buf[0] = 0x01; buf[4] = 0x02;
    uint8_t *chunk = buf + 64;
    chunk[0] = 0xEF; chunk[1] = 0xBE; chunk[2] = 0xAD; chunk[3] = 0xDE;
    chunk[4] = 0x01;
    *(uint32_t*)(chunk + 8) = (uint32_t)sz;
    *(uint32_t*)(chunk + 16) = 128;

    _Float16 *mask = (_Float16*)(buf + 128);
    for (int h = 0; h < heads; h++) {
        for (int q = 0; q < seq_len; q++) {
            for (int k = 0; k < seq_len; k++) {
                int idx = h * seq_len * seq_len + q * seq_len + k;
                mask[idx] = (k <= q) ? (_Float16)0.0f : (_Float16)(-1e4f);
            }
        }
    }
    return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

// Generate MIL for forward attention (RMSNorm + QKV + SDPA + Wo)
static NSString *gen_sdpa_fwd_taps(const ModelConfig *cfg) {
    int DIM = cfg->dim;
    int SEQ = cfg->seq_len;
    int HEADS = cfg->n_heads;
    int HD = cfg->head_dim;

    return [NSString stringWithFormat:
        @"program(1.3) {\n"
        @"  func main<ios18>(tensor<fp32,[1,%d,1,%d]> x) {\n"
        @"    string fp16 = const()[val=string(\"fp16\")];\n"
        @"    tensor<fp16,[1,%d,1,%d]> x16 = cast(dtype=fp16,x=x);\n"
        // RMSNorm1
        @"    tensor<fp16,[1,%d,1,%d]> rms1 = const()[val=tensor<fp16,[1,%d,1,%d]>(BLOBFILE(path=string(\"@model_path/weights/rms1.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[1,1,1,%d]> reduce = reduce_sum(axes=tensor<int32,[1]>([1]),keep_dims=bool(true),x=mul(x=x16,y=x16));\n"
        @"    tensor<fp16,[1,1,1,%d]> mean = mul(x=reduce,y=const()[val=fp16(%e)]);\n"
        @"    tensor<fp16,[1,1,1,%d]> add_eps = add(x=mean,y=const()[val=fp16(1e-5)]);\n"
        @"    tensor<fp16,[1,1,1,%d]> rsqrt = rsqrt(x=add_eps);\n"
        @"    tensor<fp16,[1,%d,1,%d]> xnorm = mul(x=mul(x=x16,y=rsqrt),y=rms1);\n"
        // QKV projections (using conv1x1)
        @"    tensor<fp16,[%d,%d,1,1]> Wq = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/wq.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[%d,%d,1,1]> Wk = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/wk.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[%d,%d,1,1]> Wv = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/wv.bin\"),offset=uint64(64)))];\n"
        @"    tensor<int32,[2]> strides = const()[val=tensor<int32,[2]>([1,1])];\n"
        @"    tensor<int32,[4]> pad = const()[val=tensor<int32,[4]>([0,0,0,0])];\n"
        @"    string pad_type = const()[val=string(\"valid\")];\n"
        @"    tensor<int32,[2]> dilations = const()[val=tensor<int32,[2]>([1,1])];\n"
        @"    int32 groups = const()[val=int32(1)];\n"
        @"    tensor<fp16,[1,%d,1,%d]> Q = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=Wq,x=xnorm);\n"
        @"    tensor<fp16,[1,%d,1,%d]> K = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=Wk,x=xnorm);\n"
        @"    tensor<fp16,[1,%d,1,%d]> V = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=Wv,x=xnorm);\n"
        // Reshape for multi-head: [1,dim,1,seq] -> [1,heads,head_dim,seq]
        @"    tensor<fp16,[1,%d,%d,%d]> Qh = reshape(shape=tensor<int32,[4]>([1,%d,%d,%d]),x=Q);\n"
        @"    tensor<fp16,[1,%d,%d,%d]> Kh = reshape(shape=tensor<int32,[4]>([1,%d,%d,%d]),x=K);\n"
        @"    tensor<fp16,[1,%d,%d,%d]> Vh = reshape(shape=tensor<int32,[4]>([1,%d,%d,%d]),x=V);\n"
        // Transpose K: [1,heads,head_dim,seq] -> [1,heads,seq,head_dim]
        @"    tensor<fp16,[1,%d,%d,%d]> Kt = transpose(perm=tensor<int32,[4]>([0,1,3,2]),x=Kh);\n"
        // Q @ K^T: [1,heads,head_dim,seq] @ [1,heads,seq,head_dim] = [1,heads,head_dim,seq] x [1,heads,seq,head_dim]
        // Actually matmul with proper dimensions
        @"    tensor<fp16,[1,%d,%d,%d]> scores_raw = matmul(transpose_x=bool(true),transpose_y=bool(false),x=Qh,y=Kt);\n"
        // Scale by 1/sqrt(head_dim)
        @"    tensor<fp16,[1,%d,%d,%d]> scores_scaled = mul(x=scores_raw,y=const()[val=fp16(%e)]);\n"
        // Apply causal mask
        @"    tensor<fp16,[1,%d,%d,%d]> mask = const()[val=tensor<fp16,[1,%d,%d,%d]>(BLOBFILE(path=string(\"@model_path/weights/mask.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[1,%d,%d,%d]> scores_masked = add(x=scores_scaled,y=mask);\n"
        // Softmax
        @"    tensor<fp16,[1,%d,%d,%d]> attn_weights = softmax(axis=int32(-1),x=scores_masked);\n"
        // attn @ V: [1,heads,seq,seq] @ [1,heads,head_dim,seq]
        @"    tensor<fp16,[1,%d,%d,%d]> attn_out_h = matmul(transpose_x=bool(false),transpose_y=bool(true),x=attn_weights,y=Vh);\n"
        // Reshape back: [1,heads,head_dim,seq] -> [1,dim,1,seq]
        @"    tensor<fp16,[1,%d,1,%d]> attn_out = reshape(shape=tensor<int32,[4]>([1,%d,1,%d]),x=attn_out_h);\n"
        // Wo projection
        @"    tensor<fp16,[%d,%d,1,1]> Wo = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/wo.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[1,%d,1,%d]> o_out = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=Wo,x=attn_out);\n"
        // Cast back to FP32
        @"    string fp32 = const()[val=string(\"fp32\")];\n"
        @"    tensor<fp32,[1,%d,1,%d]> out = cast(dtype=fp32,x=o_out);\n"
        @"  } -> (out);\n"
        @"}\n",
        // Main input
        DIM, SEQ,
        DIM, SEQ,
        // RMSNorm
        DIM, SEQ, DIM, SEQ,
        SEQ,
        SEQ, 1.0f/DIM,
        SEQ,
        SEQ,
        DIM, SEQ,
        // QKV weights
        DIM, DIM, DIM, DIM,
        DIM, DIM, DIM, DIM,
        DIM, DIM, DIM, DIM,
        // QKV outputs
        DIM, SEQ,
        DIM, SEQ,
        DIM, SEQ,
        // Reshape to multi-head
        HEADS, HD, SEQ, HEADS, HD, SEQ,
        HEADS, HD, SEQ, HEADS, HD, SEQ,
        HEADS, HD, SEQ, HEADS, HD, SEQ,
        // Transpose K
        HEADS, SEQ, HD,
        // Attention scores
        HEADS, SEQ, SEQ,
        HEADS, SEQ, SEQ, 1.0f/sqrtf((float)HD),
        // Mask
        HEADS, SEQ, SEQ, HEADS, SEQ, SEQ,
        HEADS, SEQ, SEQ,
        // Softmax
        HEADS, SEQ, SEQ,
        // Attention output
        HEADS, HD, SEQ,
        DIM, SEQ, DIM, SEQ,
        // Wo
        DIM, DIM, DIM, DIM,
        DIM, SEQ,
        // Final output
        DIM, SEQ
    ];
}

// Generate MIL for forward FFN (RMSNorm + W1/W3 + SiLU + W2)
static NSString *gen_ffn_fwd_taps(const ModelConfig *cfg) {
    int DIM = cfg->dim;
    int HIDDEN = cfg->hidden_dim;
    int SEQ = cfg->seq_len;

    return [NSString stringWithFormat:
        @"program(1.3) {\n"
        @"  func main<ios18>(tensor<fp32,[1,%d,1,%d]> x) {\n"
        @"    string fp16 = const()[val=string(\"fp16\")];\n"
        @"    tensor<fp16,[1,%d,1,%d]> x16 = cast(dtype=fp16,x=x);\n"
        // RMSNorm2
        @"    tensor<fp16,[1,%d,1,%d]> rms2 = const()[val=tensor<fp16,[1,%d,1,%d]>(BLOBFILE(path=string(\"@model_path/weights/rms2.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[1,1,1,%d]> reduce = reduce_sum(axes=tensor<int32,[1]>([1]),keep_dims=bool(true),x=mul(x=x16,y=x16));\n"
        @"    tensor<fp16,[1,1,1,%d]> mean = mul(x=reduce,y=const()[val=fp16(%e)]);\n"
        @"    tensor<fp16,[1,1,1,%d]> add_eps = add(x=mean,y=const()[val=fp16(1e-5)]);\n"
        @"    tensor<fp16,[1,1,1,%d]> rsqrt = rsqrt(x=add_eps);\n"
        @"    tensor<fp16,[1,%d,1,%d]> xnorm = mul(x=mul(x=x16,y=rsqrt),y=rms2);\n"
        // W1 and W3 projections
        @"    tensor<fp16,[%d,%d,1,1]> W1 = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/w1.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[%d,%d,1,1]> W3 = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/w3.bin\"),offset=uint64(64)))];\n"
        @"    tensor<int32,[2]> strides = const()[val=tensor<int32,[2]>([1,1])];\n"
        @"    tensor<int32,[4]> pad = const()[val=tensor<int32,[4]>([0,0,0,0])];\n"
        @"    string pad_type = const()[val=string(\"valid\")];\n"
        @"    tensor<int32,[2]> dilations = const()[val=tensor<int32,[2]>([1,1])];\n"
        @"    int32 groups = const()[val=int32(1)];\n"
        @"    tensor<fp16,[1,%d,1,%d]> h1 = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=W1,x=xnorm);\n"
        @"    tensor<fp16,[1,%d,1,%d]> h3 = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=W3,x=xnorm);\n"
        // SiLU(h1) * h3
        @"    tensor<fp16,[1,%d,1,%d]> neg_h1 = mul(x=h1,y=const()[val=fp16(-1.0)]);\n"
        @"    tensor<fp16,[1,%d,1,%d]> exp_neg = exp(x=neg_h1);\n"
        @"    tensor<fp16,[1,%d,1,%d]> one_plus = add(x=const()[val=fp16(1.0)],y=exp_neg);\n"
        @"    tensor<fp16,[1,%d,1,%d]> sigmoid = real_div(x=const()[val=fp16(1.0)],y=one_plus);\n"
        @"    tensor<fp16,[1,%d,1,%d]> silu = mul(x=h1,y=sigmoid);\n"
        @"    tensor<fp16,[1,%d,1,%d]> gated = mul(x=silu,y=h3);\n"
        // W2 projection
        @"    tensor<fp16,[%d,%d,1,1]> W2 = const()[val=tensor<fp16,[%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/w2.bin\"),offset=uint64(64)))];\n"
        @"    tensor<fp16,[1,%d,1,%d]> ffn_out = conv(dilations=dilations,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=W2,x=gated);\n"
        // Cast back to FP32
        @"    string fp32 = const()[val=string(\"fp32\")];\n"
        @"    tensor<fp32,[1,%d,1,%d]> out = cast(dtype=fp32,x=ffn_out);\n"
        @"  } -> (out);\n"
        @"}\n",
        // Main input
        DIM, SEQ,
        DIM, SEQ,
        // RMSNorm
        DIM, SEQ, DIM, SEQ,
        SEQ,
        SEQ, 1.0f/DIM,
        SEQ,
        SEQ,
        DIM, SEQ,
        // W1, W3 weights
        HIDDEN, DIM, HIDDEN, DIM,
        HIDDEN, DIM, HIDDEN, DIM,
        // h1, h3
        HIDDEN, SEQ,
        HIDDEN, SEQ,
        // SiLU computation
        HIDDEN, SEQ,
        HIDDEN, SEQ,
        HIDDEN, SEQ,
        HIDDEN, SEQ,
        HIDDEN, SEQ,
        HIDDEN, SEQ,
        // W2
        DIM, HIDDEN, DIM, HIDDEN,
        DIM, SEQ,
        // Output
        DIM, SEQ
    ];
}

// Compile kernel with weights
static Kern *compile_kern_mil_w(NSString *mil, NSDictionary *weights, size_t in_bytes, size_t out_bytes) {
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];

    ane_init();
    NSError *e = nil;

    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
        g_D, @selector(modelWithMILText:weights:optionsPlist:),
        milData, weights, nil);
    if (!desc) {
        printf("Failed to create model descriptor\n");
        return NULL;
    }

    id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
        g_I, @selector(inMemoryModelWithDescriptor:), desc);

    id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];

    // Write weight blobs
    for (NSString *key in weights) {
        NSString *filename = [key stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
        NSString *fullPath = [td stringByAppendingPathComponent:filename];
        NSData *blob = weights[key][@"data"];
        [blob writeToFile:fullPath atomically:YES];
    }

    if (!((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e)) {
        fprintf(stderr, "ANE compile failed: %s\n", [[e description] UTF8String]);
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }

    if (!((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e)) {
        fprintf(stderr, "ANE load failed: %s\n", [[e description] UTF8String]);
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }

    Kern *k = (Kern*)calloc(1, sizeof(Kern));
    k->model = (__bridge void*)mdl;
    k->tmpDir = (__bridge void*)td;

    // Create IOSurfaces
    k->ioIn = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(in_bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(in_bytes),
        (id)kIOSurfaceAllocSize: @(in_bytes),
        (id)kIOSurfacePixelFormat: @0
    });

    k->ioOut = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(out_bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(out_bytes),
        (id)kIOSurfaceAllocSize: @(out_bytes),
        (id)kIOSurfacePixelFormat: @0
    });

    // Build request
    id ioIn = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), k->ioIn);
    id ioOut = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), k->ioOut);

    k->request = (__bridge void*)((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
        g_AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[ioIn], @[@0], @[ioOut], @[@0], nil, nil, @0);

    g_compile_count++;
    return k;
}

// Evaluate ANE kernel
__attribute__((unused))
static bool ane_eval(Kern *k) {
    NSError *e = nil;
    id mdl = (__bridge id)k->model;
    id req = (__bridge id)k->request;
    return ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
        mdl, @selector(evaluateWithQoS:options:request:error:),
        21, @{}, req, &e);
}

// Free kernel
static void free_kern(Kern *k) {
    if (!k) return;
    NSError *e = nil;
    id mdl = (__bridge id)k->model;
    ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
        mdl, @selector(unloadWithQoS:error:), 21, &e);
    CFRelease(k->ioIn);
    CFRelease(k->ioOut);
    NSString *td = (__bridge NSString*)k->tmpDir;
    [[NSFileManager defaultManager] removeItemAtPath:td error:nil];
    free(k);
}
