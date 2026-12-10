; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@global_smem = external local_unnamed_addr addrspace(3) global [0 x i8], align 16

; Function Attrs: nofree nounwind
define amdgpu_kernel void @_dot_kernel(ptr addrspace(1) inreg readonly nocapture %0, ptr addrspace(1) inreg readonly nocapture %1, ptr addrspace(1) inreg writeonly nocapture %2, i32 inreg %3, i32 inreg %4, i32 inreg %5, ptr addrspace(1) inreg readnone nocapture %6, ptr addrspace(1) inreg readnone nocapture %7) local_unnamed_addr #0 !dbg !4 {
  %9 = tail call i32 @llvm.amdgcn.workgroup.id.x(), !dbg !7
  %10 = tail call i32 @llvm.amdgcn.workgroup.id.y(), !dbg !8
  %11 = shl i32 %9, 5, !dbg !9
  %12 = tail call i32 @llvm.amdgcn.workitem.id.x(), !dbg !10
  %13 = and i32 %12, 192, !dbg !10
  %14 = lshr exact i32 %13, 6, !dbg !10
  %15 = or i32 %14, 4, !dbg !10
  %16 = or i32 %14, 8, !dbg !10
  %17 = or i32 %14, 12, !dbg !10
  %18 = or i32 %14, 16, !dbg !10
  %19 = or i32 %14, 20, !dbg !10
  %20 = or i32 %14, 24, !dbg !10
  %21 = or i32 %14, 28, !dbg !10
  %22 = shl i32 %10, 6, !dbg !11
  %23 = and i32 %12, 63, !dbg !12
  %24 = or i32 %22, %23, !dbg !13
  %25 = sext i32 %24 to i64, !dbg !14
  %26 = icmp sgt i32 %5, 0, !dbg !15
  br i1 %26, label %.lr.ph, label %.._crit_edge_crit_edge, !dbg !15

.._crit_edge_crit_edge:                           ; preds = %8
  %.pre = shl nuw nsw i32 %12, 2, !dbg !16
  %.pre49 = shl nuw nsw i32 %12, 1, !dbg !16
  br label %._crit_edge, !dbg !15

.lr.ph:                                           ; preds = %8
  %27 = shl i32 %4, 5, !dbg !17
  %28 = mul i32 %4, %21, !dbg !18
  %29 = sext i32 %28 to i64, !dbg !19
  %30 = getelementptr bfloat, ptr addrspace(1) %1, i64 %29, !dbg !19
  %31 = getelementptr bfloat, ptr addrspace(1) %30, i64 %25, !dbg !14
  %32 = mul i32 %4, %20, !dbg !18
  %33 = sext i32 %32 to i64, !dbg !19
  %34 = getelementptr bfloat, ptr addrspace(1) %1, i64 %33, !dbg !19
  %35 = getelementptr bfloat, ptr addrspace(1) %34, i64 %25, !dbg !14
  %36 = mul i32 %4, %19, !dbg !18
  %37 = sext i32 %36 to i64, !dbg !19
  %38 = getelementptr bfloat, ptr addrspace(1) %1, i64 %37, !dbg !19
  %39 = getelementptr bfloat, ptr addrspace(1) %38, i64 %25, !dbg !14
  %40 = mul i32 %4, %18, !dbg !18
  %41 = sext i32 %40 to i64, !dbg !19
  %42 = getelementptr bfloat, ptr addrspace(1) %1, i64 %41, !dbg !19
  %43 = getelementptr bfloat, ptr addrspace(1) %42, i64 %25, !dbg !14
  %44 = mul i32 %4, %17, !dbg !18
  %45 = sext i32 %44 to i64, !dbg !19
  %46 = getelementptr bfloat, ptr addrspace(1) %1, i64 %45, !dbg !19
  %47 = getelementptr bfloat, ptr addrspace(1) %46, i64 %25, !dbg !14
  %48 = mul i32 %4, %16, !dbg !18
  %49 = sext i32 %48 to i64, !dbg !19
  %50 = getelementptr bfloat, ptr addrspace(1) %1, i64 %49, !dbg !19
  %51 = getelementptr bfloat, ptr addrspace(1) %50, i64 %25, !dbg !14
  %52 = mul i32 %4, %15, !dbg !18
  %53 = sext i32 %52 to i64, !dbg !19
  %54 = getelementptr bfloat, ptr addrspace(1) %1, i64 %53, !dbg !19
  %55 = getelementptr bfloat, ptr addrspace(1) %54, i64 %25, !dbg !14
  %56 = mul i32 %4, %14, !dbg !18
  %57 = sext i32 %56 to i64, !dbg !19
  %58 = getelementptr bfloat, ptr addrspace(1) %1, i64 %57, !dbg !19
  %59 = getelementptr bfloat, ptr addrspace(1) %58, i64 %25, !dbg !14
  %60 = lshr i32 %12, 5, !dbg !10
  %61 = or i32 %60, %11, !dbg !20
  %62 = or i32 %61, 24, !dbg !20
  %63 = mul i32 %5, %62, !dbg !21
  %64 = sext i32 %63 to i64, !dbg !22
  %65 = getelementptr bfloat, ptr addrspace(1) %0, i64 %64, !dbg !22
  %66 = and i32 %12, 31, !dbg !23
  %67 = zext i32 %66 to i64, !dbg !24
  %68 = getelementptr bfloat, ptr addrspace(1) %65, i64 %67, !dbg !24
  %69 = and i32 %60, 7, !dbg !10
  %70 = or i32 %69, %11, !dbg !20
  %71 = or i32 %70, 16, !dbg !20
  %72 = mul i32 %5, %71, !dbg !21
  %73 = sext i32 %72 to i64, !dbg !22
  %74 = getelementptr bfloat, ptr addrspace(1) %0, i64 %73, !dbg !22
  %75 = getelementptr bfloat, ptr addrspace(1) %74, i64 %67, !dbg !24
  %76 = or i32 %70, 8, !dbg !20
  %77 = mul i32 %5, %76, !dbg !21
  %78 = sext i32 %77 to i64, !dbg !22
  %79 = getelementptr bfloat, ptr addrspace(1) %0, i64 %78, !dbg !22
  %80 = getelementptr bfloat, ptr addrspace(1) %79, i64 %67, !dbg !24
  %81 = mul i32 %5, %70, !dbg !21
  %82 = sext i32 %81 to i64, !dbg !22
  %83 = getelementptr bfloat, ptr addrspace(1) %0, i64 %82, !dbg !22
  %84 = getelementptr bfloat, ptr addrspace(1) %83, i64 %67, !dbg !24
  %85 = shl nuw nsw i32 %12, 1
  %86 = and i32 %85, 510
  %87 = lshr exact i32 %13, 3
  %88 = xor i32 %86, %87
  %89 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %88
  %90 = getelementptr inbounds i8, ptr addrspace(3) %89, i32 1024
  %91 = xor i32 %88, 544
  %92 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %91
  %93 = getelementptr inbounds i8, ptr addrspace(3) %92, i32 1024
  %94 = and i32 %12, 15
  %95 = shl nuw nsw i32 %94, 6
  %96 = shl nuw nsw i32 %12, 2
  %97 = and i32 %96, 56
  %98 = and i32 %12, 48
  %99 = lshr exact i32 %98, 1
  %100 = or i32 %95, %97
  %101 = xor i32 %100, %99
  %102 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %101
  %103 = getelementptr inbounds i8, ptr addrspace(3) %102, i32 1024
  %104 = xor i32 %101, 32
  %105 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %104
  %106 = getelementptr inbounds i8, ptr addrspace(3) %105, i32 1024
  %107 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %86
  %108 = getelementptr inbounds i8, ptr addrspace(3) %107, i32 512
  %109 = getelementptr inbounds i8, ptr addrspace(3) %107, i32 1024
  %110 = or i32 %85, 1536
  %111 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %110
  %112 = getelementptr inbounds i8, ptr addrspace(3) %107, i32 2048
  %113 = getelementptr inbounds i8, ptr addrspace(3) %107, i32 2560
  %114 = getelementptr inbounds i8, ptr addrspace(3) %107, i32 3072
  %115 = or i32 %85, 3584
  %116 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %115
  %117 = shl nuw nsw i32 %98, 5
  %118 = shl nuw nsw i32 %94, 1
  %119 = lshr exact i32 %13, 1
  %120 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %117
  %121 = getelementptr inbounds i8, ptr addrspace(3) %120, i32 %118
  %122 = getelementptr inbounds i8, ptr addrspace(3) %121, i32 %119
  %123 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 128
  %124 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 256
  %125 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 384
  %126 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 2048
  %127 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 2176
  %128 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 2304
  %129 = getelementptr inbounds i8, ptr addrspace(3) %122, i32 2432
  %130 = sext i32 %27 to i64
  br label %131, !dbg !15

131:                                              ; preds = %.lr.ph, %131
  %132 = phi float [ 0.000000e+00, %.lr.ph ], [ %181, %131 ]
  %133 = phi float [ 0.000000e+00, %.lr.ph ], [ %182, %131 ]
  %134 = phi float [ 0.000000e+00, %.lr.ph ], [ %183, %131 ]
  %135 = phi float [ 0.000000e+00, %.lr.ph ], [ %184, %131 ]
  %136 = phi float [ 0.000000e+00, %.lr.ph ], [ %191, %131 ]
  %137 = phi float [ 0.000000e+00, %.lr.ph ], [ %192, %131 ]
  %138 = phi float [ 0.000000e+00, %.lr.ph ], [ %193, %131 ]
  %139 = phi float [ 0.000000e+00, %.lr.ph ], [ %194, %131 ]
  %.pn947 = phi ptr addrspace(1) [ %31, %.lr.ph ], [ %206, %131 ]
  %.pn1146 = phi ptr addrspace(1) [ %35, %.lr.ph ], [ %205, %131 ]
  %.pn1345 = phi ptr addrspace(1) [ %39, %.lr.ph ], [ %204, %131 ]
  %.pn1544 = phi ptr addrspace(1) [ %43, %.lr.ph ], [ %203, %131 ]
  %.pn1743 = phi ptr addrspace(1) [ %47, %.lr.ph ], [ %202, %131 ]
  %.pn1942 = phi ptr addrspace(1) [ %51, %.lr.ph ], [ %201, %131 ]
  %.pn2141 = phi ptr addrspace(1) [ %55, %.lr.ph ], [ %200, %131 ]
  %.pn2340 = phi ptr addrspace(1) [ %59, %.lr.ph ], [ %199, %131 ]
  %.pn139 = phi ptr addrspace(1) [ %68, %.lr.ph ], [ %198, %131 ]
  %.pn338 = phi ptr addrspace(1) [ %75, %.lr.ph ], [ %197, %131 ]
  %.pn537 = phi ptr addrspace(1) [ %80, %.lr.ph ], [ %196, %131 ]
  %.pn736 = phi ptr addrspace(1) [ %84, %.lr.ph ], [ %195, %131 ]
  %140 = phi i32 [ 0, %.lr.ph ], [ %207, %131 ]
  %141 = load <1 x bfloat>, ptr addrspace(1) %.pn736, align 2, !dbg !25
  %142 = load <1 x bfloat>, ptr addrspace(1) %.pn537, align 2, !dbg !25
  %143 = load <1 x bfloat>, ptr addrspace(1) %.pn338, align 2, !dbg !25
  %144 = load <1 x bfloat>, ptr addrspace(1) %.pn139, align 2, !dbg !25
  %145 = load <1 x bfloat>, ptr addrspace(1) %.pn2340, align 2, !dbg !26
  %146 = load <1 x bfloat>, ptr addrspace(1) %.pn2141, align 2, !dbg !26
  %147 = load <1 x bfloat>, ptr addrspace(1) %.pn1942, align 2, !dbg !26
  %148 = load <1 x bfloat>, ptr addrspace(1) %.pn1743, align 2, !dbg !26
  %149 = load <1 x bfloat>, ptr addrspace(1) %.pn1544, align 2, !dbg !26
  %150 = load <1 x bfloat>, ptr addrspace(1) %.pn1345, align 2, !dbg !26
  %151 = load <1 x bfloat>, ptr addrspace(1) %.pn1146, align 2, !dbg !26
  %152 = load <1 x bfloat>, ptr addrspace(1) %.pn947, align 2, !dbg !26
  tail call void @llvm.amdgcn.s.waitcnt(i32 49279), !dbg !25
  tail call void @llvm.amdgcn.s.barrier(), !dbg !25
  store <1 x bfloat> %141, ptr addrspace(3) %89, align 2, !dbg !25
  store <1 x bfloat> %143, ptr addrspace(3) %90, align 2, !dbg !25
  store <1 x bfloat> %142, ptr addrspace(3) %92, align 2, !dbg !25
  store <1 x bfloat> %144, ptr addrspace(3) %93, align 2, !dbg !25
  tail call void @llvm.amdgcn.s.waitcnt(i32 49279), !dbg !25
  tail call void @llvm.amdgcn.s.barrier(), !dbg !25
  %153 = load <4 x i16>, ptr addrspace(3) %102, align 8, !dbg !25
  %154 = load <4 x i16>, ptr addrspace(3) %103, align 8, !dbg !25
  %155 = load <4 x i16>, ptr addrspace(3) %105, align 8, !dbg !25
  %156 = load <4 x i16>, ptr addrspace(3) %106, align 8, !dbg !25
  tail call void @llvm.amdgcn.s.waitcnt(i32 49279), !dbg !26
  tail call void @llvm.amdgcn.s.barrier(), !dbg !26
  store <1 x bfloat> %145, ptr addrspace(3) %107, align 2, !dbg !26
  store <1 x bfloat> %146, ptr addrspace(3) %108, align 2, !dbg !26
  store <1 x bfloat> %147, ptr addrspace(3) %109, align 2, !dbg !26
  store <1 x bfloat> %148, ptr addrspace(3) %111, align 2, !dbg !26
  store <1 x bfloat> %149, ptr addrspace(3) %112, align 2, !dbg !26
  store <1 x bfloat> %150, ptr addrspace(3) %113, align 2, !dbg !26
  store <1 x bfloat> %151, ptr addrspace(3) %114, align 2, !dbg !26
  store <1 x bfloat> %152, ptr addrspace(3) %116, align 2, !dbg !26
  tail call void @llvm.amdgcn.s.waitcnt(i32 49279), !dbg !26
  tail call void @llvm.amdgcn.s.barrier(), !dbg !26
  %157 = load <1 x i16>, ptr addrspace(3) %122, align 2, !dbg !26
  %158 = load <1 x i16>, ptr addrspace(3) %123, align 2, !dbg !26
  %159 = load <1 x i16>, ptr addrspace(3) %124, align 2, !dbg !26
  %160 = shufflevector <1 x i16> %159, <1 x i16> poison, <4 x i32> <i32 0, i32 poison, i32 poison, i32 poison>
  %161 = load <1 x i16>, ptr addrspace(3) %125, align 2, !dbg !26
  %162 = shufflevector <1 x i16> %161, <1 x i16> poison, <4 x i32> <i32 0, i32 poison, i32 poison, i32 poison>
  %163 = load <1 x i16>, ptr addrspace(3) %126, align 2, !dbg !26
  %164 = load <1 x i16>, ptr addrspace(3) %127, align 2, !dbg !26
  %165 = load <1 x i16>, ptr addrspace(3) %128, align 2, !dbg !26
  %166 = shufflevector <1 x i16> %165, <1 x i16> poison, <4 x i32> <i32 0, i32 poison, i32 poison, i32 poison>
  %167 = load <1 x i16>, ptr addrspace(3) %129, align 2, !dbg !26
  %168 = shufflevector <1 x i16> %167, <1 x i16> poison, <4 x i32> <i32 0, i32 poison, i32 poison, i32 poison>
  %169 = shufflevector <1 x i16> %157, <1 x i16> %158, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>, !dbg !27
  %170 = shufflevector <4 x i16> %169, <4 x i16> %160, <4 x i32> <i32 0, i32 1, i32 4, i32 poison>, !dbg !27
  %171 = shufflevector <4 x i16> %170, <4 x i16> %162, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !27
  %172 = shufflevector <1 x i16> %163, <1 x i16> %164, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>, !dbg !27
  %173 = shufflevector <4 x i16> %172, <4 x i16> %166, <4 x i32> <i32 0, i32 1, i32 4, i32 poison>, !dbg !27
  %174 = shufflevector <4 x i16> %173, <4 x i16> %168, <4 x i32> <i32 0, i32 1, i32 2, i32 4>, !dbg !27
  %175 = insertelement <4 x float> poison, float %132, i64 0, !dbg !27
  %176 = insertelement <4 x float> %175, float %133, i64 1, !dbg !27
  %177 = insertelement <4 x float> %176, float %134, i64 2, !dbg !27
  %178 = insertelement <4 x float> %177, float %135, i64 3, !dbg !27
  %179 = tail call <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16(<4 x i16> %153, <4 x i16> %171, <4 x float> %178, i1 false, i1 false), !dbg !27
  %180 = tail call <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16(<4 x i16> %155, <4 x i16> %174, <4 x float> %179, i1 false, i1 false), !dbg !27
  %181 = extractelement <4 x float> %180, i64 0, !dbg !27
  %182 = extractelement <4 x float> %180, i64 1, !dbg !27
  %183 = extractelement <4 x float> %180, i64 2, !dbg !27
  %184 = extractelement <4 x float> %180, i64 3, !dbg !27
  %185 = insertelement <4 x float> poison, float %136, i64 0, !dbg !27
  %186 = insertelement <4 x float> %185, float %137, i64 1, !dbg !27
  %187 = insertelement <4 x float> %186, float %138, i64 2, !dbg !27
  %188 = insertelement <4 x float> %187, float %139, i64 3, !dbg !27
  %189 = tail call <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16(<4 x i16> %154, <4 x i16> %171, <4 x float> %188, i1 false, i1 false), !dbg !27
  %190 = tail call <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16(<4 x i16> %156, <4 x i16> %174, <4 x float> %189, i1 false, i1 false), !dbg !27
  %191 = extractelement <4 x float> %190, i64 0, !dbg !27
  %192 = extractelement <4 x float> %190, i64 1, !dbg !27
  %193 = extractelement <4 x float> %190, i64 2, !dbg !27
  %194 = extractelement <4 x float> %190, i64 3, !dbg !27
  %195 = getelementptr i8, ptr addrspace(1) %.pn736, i64 64, !dbg !28
  %196 = getelementptr i8, ptr addrspace(1) %.pn537, i64 64, !dbg !28
  %197 = getelementptr i8, ptr addrspace(1) %.pn338, i64 64, !dbg !28
  %198 = getelementptr i8, ptr addrspace(1) %.pn139, i64 64, !dbg !28
  %199 = getelementptr bfloat, ptr addrspace(1) %.pn2340, i64 %130, !dbg !29
  %200 = getelementptr bfloat, ptr addrspace(1) %.pn2141, i64 %130, !dbg !29
  %201 = getelementptr bfloat, ptr addrspace(1) %.pn1942, i64 %130, !dbg !29
  %202 = getelementptr bfloat, ptr addrspace(1) %.pn1743, i64 %130, !dbg !29
  %203 = getelementptr bfloat, ptr addrspace(1) %.pn1544, i64 %130, !dbg !29
  %204 = getelementptr bfloat, ptr addrspace(1) %.pn1345, i64 %130, !dbg !29
  %205 = getelementptr bfloat, ptr addrspace(1) %.pn1146, i64 %130, !dbg !29
  %206 = getelementptr bfloat, ptr addrspace(1) %.pn947, i64 %130, !dbg !29
  %207 = add i32 %140, 32, !dbg !15
  %208 = icmp slt i32 %207, %5, !dbg !15
  br i1 %208, label %131, label %._crit_edge, !dbg !15

._crit_edge:                                      ; preds = %131, %.._crit_edge_crit_edge
  %.pre-phi50 = phi i32 [ %.pre49, %.._crit_edge_crit_edge ], [ %85, %131 ], !dbg !16
  %.pre-phi = phi i32 [ %.pre, %.._crit_edge_crit_edge ], [ %96, %131 ], !dbg !16
  %209 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %181, %131 ]
  %210 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %182, %131 ]
  %211 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %183, %131 ]
  %212 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %184, %131 ]
  %213 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %191, %131 ]
  %214 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %192, %131 ]
  %215 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %193, %131 ]
  %216 = phi float [ 0.000000e+00, %.._crit_edge_crit_edge ], [ %194, %131 ]
  %217 = or i32 %21, %11, !dbg !20
  %218 = or i32 %20, %11, !dbg !20
  %219 = or i32 %19, %11, !dbg !20
  %220 = or i32 %18, %11, !dbg !20
  %221 = or i32 %17, %11, !dbg !20
  %222 = or i32 %16, %11, !dbg !20
  %223 = or i32 %15, %11, !dbg !20
  %224 = or i32 %14, %11, !dbg !20
  %225 = mul i32 %4, %224, !dbg !30
  %226 = mul i32 %4, %223, !dbg !30
  %227 = mul i32 %4, %222, !dbg !30
  %228 = mul i32 %4, %221, !dbg !30
  %229 = mul i32 %4, %220, !dbg !30
  %230 = mul i32 %4, %219, !dbg !30
  %231 = mul i32 %4, %218, !dbg !30
  %232 = mul i32 %4, %217, !dbg !30
  %233 = sext i32 %225 to i64, !dbg !31
  %234 = getelementptr float, ptr addrspace(1) %2, i64 %233, !dbg !31
  %235 = sext i32 %226 to i64, !dbg !31
  %236 = getelementptr float, ptr addrspace(1) %2, i64 %235, !dbg !31
  %237 = sext i32 %227 to i64, !dbg !31
  %238 = getelementptr float, ptr addrspace(1) %2, i64 %237, !dbg !31
  %239 = sext i32 %228 to i64, !dbg !31
  %240 = getelementptr float, ptr addrspace(1) %2, i64 %239, !dbg !31
  %241 = sext i32 %229 to i64, !dbg !31
  %242 = getelementptr float, ptr addrspace(1) %2, i64 %241, !dbg !31
  %243 = sext i32 %230 to i64, !dbg !31
  %244 = getelementptr float, ptr addrspace(1) %2, i64 %243, !dbg !31
  %245 = sext i32 %231 to i64, !dbg !31
  %246 = getelementptr float, ptr addrspace(1) %2, i64 %245, !dbg !31
  %247 = sext i32 %232 to i64, !dbg !31
  %248 = getelementptr float, ptr addrspace(1) %2, i64 %247, !dbg !31
  %249 = getelementptr float, ptr addrspace(1) %234, i64 %25, !dbg !32
  %250 = getelementptr float, ptr addrspace(1) %236, i64 %25, !dbg !32
  %251 = getelementptr float, ptr addrspace(1) %238, i64 %25, !dbg !32
  %252 = getelementptr float, ptr addrspace(1) %240, i64 %25, !dbg !32
  %253 = getelementptr float, ptr addrspace(1) %242, i64 %25, !dbg !32
  %254 = getelementptr float, ptr addrspace(1) %244, i64 %25, !dbg !32
  %255 = getelementptr float, ptr addrspace(1) %246, i64 %25, !dbg !32
  %256 = getelementptr float, ptr addrspace(1) %248, i64 %25, !dbg !32
  tail call void @llvm.amdgcn.s.waitcnt(i32 49279), !dbg !16
  tail call void @llvm.amdgcn.s.barrier(), !dbg !16
  %257 = shl nuw nsw i32 %12, 7, !dbg !16
  %258 = and i32 %257, 4864, !dbg !16
  %259 = and i32 %.pre-phi, 24, !dbg !16
  %260 = shl nuw nsw i32 %12, 11, !dbg !16
  %261 = and i32 %260, 2048, !dbg !16
  %262 = and i32 %12, 8, !dbg !16
  %263 = icmp eq i32 %262, 0, !dbg !16
  %264 = select i1 %263, i32 0, i32 1088, !dbg !16
  %265 = and i32 %.pre-phi50, 32, !dbg !16
  %266 = or i32 %258, %261, !dbg !16
  %267 = or i32 %266, %265, !dbg !16
  %268 = or i32 %259, %13, !dbg !16
  %269 = xor i32 %268, %264, !dbg !16
  %270 = or i32 %267, %269, !dbg !16
  %271 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %270, !dbg !16
  %272 = insertelement <2 x float> poison, float %209, i64 0, !dbg !16
  %273 = insertelement <2 x float> %272, float %213, i64 1, !dbg !16
  store <2 x float> %273, ptr addrspace(3) %271, align 8, !dbg !16
  %274 = xor i32 %270, 8, !dbg !16
  %275 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %274, !dbg !16
  %276 = insertelement <2 x float> poison, float %210, i64 0, !dbg !16
  %277 = insertelement <2 x float> %276, float %214, i64 1, !dbg !16
  store <2 x float> %277, ptr addrspace(3) %275, align 8, !dbg !16
  %278 = xor i32 %270, 16, !dbg !16
  %279 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %278, !dbg !16
  %280 = insertelement <2 x float> poison, float %211, i64 0, !dbg !16
  %281 = insertelement <2 x float> %280, float %215, i64 1, !dbg !16
  store <2 x float> %281, ptr addrspace(3) %279, align 8, !dbg !16
  %282 = xor i32 %270, 24, !dbg !16
  %283 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %282, !dbg !16
  %284 = insertelement <2 x float> poison, float %212, i64 0, !dbg !16
  %285 = insertelement <2 x float> %284, float %216, i64 1, !dbg !16
  store <2 x float> %285, ptr addrspace(3) %283, align 8, !dbg !16
  fence syncscope("workgroup") release, !dbg !16
  tail call void @llvm.amdgcn.s.barrier(), !dbg !16
  fence syncscope("workgroup") acquire, !dbg !16
  %286 = shl nuw nsw i32 %12, 5, !dbg !16
  %287 = and i32 %286, 2080, !dbg !16
  %288 = and i32 %.pre-phi, 192, !dbg !16
  %289 = and i32 %.pre-phi50, 24, !dbg !16
  %290 = and i32 %260, 4096, !dbg !16
  %291 = and i32 %12, 128, !dbg !16
  %292 = icmp eq i32 %291, 0, !dbg !16
  %293 = select i1 %292, i32 0, i32 264, !dbg !16
  %294 = or i32 %287, %288, !dbg !16
  %295 = xor i32 %293, %289, !dbg !16
  %296 = or i32 %294, %290, !dbg !16
  %297 = or i32 %296, %295, !dbg !16
  %298 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %297, !dbg !16
  %299 = load <2 x float>, ptr addrspace(3) %298, align 8, !dbg !16
  %300 = xor i32 %297, 528, !dbg !16
  %301 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %300, !dbg !16
  %302 = load <2 x float>, ptr addrspace(3) %301, align 8, !dbg !16
  %303 = xor i32 %297, 1088, !dbg !16
  %304 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %303, !dbg !16
  %305 = load <2 x float>, ptr addrspace(3) %304, align 8, !dbg !16
  %306 = xor i32 %297, 1616, !dbg !16
  %307 = getelementptr inbounds i8, ptr addrspace(3) @global_smem, i32 %306, !dbg !16
  %308 = load <2 x float>, ptr addrspace(3) %307, align 8, !dbg !16
  %309 = shufflevector <2 x float> %299, <2 x float> poison, <1 x i32> zeroinitializer, !dbg !16
  store <1 x float> %309, ptr addrspace(1) %249, align 4, !dbg !16
  %310 = shufflevector <2 x float> %302, <2 x float> poison, <1 x i32> zeroinitializer, !dbg !16
  store <1 x float> %310, ptr addrspace(1) %250, align 4, !dbg !16
  %311 = shufflevector <2 x float> %305, <2 x float> poison, <1 x i32> zeroinitializer, !dbg !16
  store <1 x float> %311, ptr addrspace(1) %251, align 4, !dbg !16
  %312 = shufflevector <2 x float> %308, <2 x float> poison, <1 x i32> zeroinitializer, !dbg !16
  store <1 x float> %312, ptr addrspace(1) %252, align 4, !dbg !16
  %313 = shufflevector <2 x float> %299, <2 x float> poison, <1 x i32> <i32 1>, !dbg !16
  store <1 x float> %313, ptr addrspace(1) %253, align 4, !dbg !16
  %314 = shufflevector <2 x float> %302, <2 x float> poison, <1 x i32> <i32 1>, !dbg !16
  store <1 x float> %314, ptr addrspace(1) %254, align 4, !dbg !16
  %315 = shufflevector <2 x float> %305, <2 x float> poison, <1 x i32> <i32 1>, !dbg !16
  store <1 x float> %315, ptr addrspace(1) %255, align 4, !dbg !16
  %316 = shufflevector <2 x float> %308, <2 x float> poison, <1 x i32> <i32 1>, !dbg !16
  store <1 x float> %316, ptr addrspace(1) %256, align 4, !dbg !16
  ret void, !dbg !33
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.y() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef  i32 @llvm.amdgcn.workitem.id.x() #1

; Function Attrs: mustprogress nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.s.waitcnt(i32 immarg) #2

; Function Attrs: convergent mustprogress nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.s.barrier() #3

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(none)
declare <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16(<4 x i16>, <4 x i16>, <4 x float>, i1, i1) #4

attributes #0 = { nofree nounwind "amdgpu-agpr-alloc"="0" "amdgpu-flat-work-group-size"="1,256" "amdgpu-waves-per-eu"="1" "denormal-fp-math-f32"="ieee" "uniform-work-group-size"="true" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { mustprogress nocallback nofree nounwind willreturn }
attributes #3 = { convergent mustprogress nocallback nofree nounwind willreturn }
attributes #4 = { convergent mustprogress nofree nounwind willreturn memory(none) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "triton", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "hsaco_probe.py", directory: "/public/home/ac9nhstknb/q4main/acceptance/checks_hsaco")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"amdhsa_code_object_version", i32 500}
!4 = distinct !DISubprogram(name: "_dot_kernel", linkageName: "_dot_kernel", scope: !1, file: !1, line: 264, type: !5, scopeLine: 264, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(cc: DW_CC_normal, types: !6)
!6 = !{}
!7 = !DILocation(line: 267, column: 26, scope: !4)
!8 = !DILocation(line: 268, column: 26, scope: !4)
!9 = !DILocation(line: 269, column: 21, scope: !4)
!10 = !DILocation(line: 269, column: 44, scope: !4)
!11 = !DILocation(line: 270, column: 21, scope: !4)
!12 = !DILocation(line: 270, column: 44, scope: !4)
!13 = !DILocation(line: 270, column: 31, scope: !4)
!14 = !DILocation(line: 273, column: 43, scope: !4)
!15 = !DILocation(line: 275, column: 25, scope: !4)
!16 = !DILocation(line: 281, column: 60, scope: !4)
!17 = !DILocation(line: 280, column: 28, scope: !4)
!18 = !DILocation(line: 273, column: 39, scope: !4)
!19 = !DILocation(line: 273, column: 21, scope: !4)
!20 = !DILocation(line: 269, column: 31, scope: !4)
!21 = !DILocation(line: 272, column: 39, scope: !4)
!22 = !DILocation(line: 272, column: 21, scope: !4)
!23 = !DILocation(line: 272, column: 50, scope: !4)
!24 = !DILocation(line: 272, column: 43, scope: !4)
!25 = !DILocation(line: 276, column: 20, scope: !4)
!26 = !DILocation(line: 277, column: 20, scope: !4)
!27 = !DILocation(line: 278, column: 25, scope: !4)
!28 = !DILocation(line: 279, column: 18, scope: !4)
!29 = !DILocation(line: 280, column: 18, scope: !4)
!30 = !DILocation(line: 281, column: 39, scope: !4)
!31 = !DILocation(line: 281, column: 21, scope: !4)
!32 = !DILocation(line: 281, column: 43, scope: !4)
!33 = !DILocation(line: 281, column: 4, scope: !4)
