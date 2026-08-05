; ModuleID = 'tiny.hip.cpp'
source_filename = "tiny.hip.cpp"
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@__hip_cuid_f71808e12ca46ef5 = addrspace(1) global i8 0
@llvm.compiler.used = appending addrspace(1) global [1 x ptr] [ptr addrspacecast (ptr addrspace(1) @__hip_cuid_f71808e12ca46ef5 to ptr)], section "llvm.metadata"

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: readwrite)
define protected amdgpu_kernel void @tiny_add(ptr addrspace(1) noalias noundef readonly captures(none) %0, ptr addrspace(1) noalias noundef readonly captures(none) %1, ptr addrspace(1) noalias noundef writeonly captures(none) %2, i32 noundef %3) local_unnamed_addr #0 {
  %5 = tail call noundef i32 @llvm.amdgcn.workgroup.id.x()
  %6 = tail call dereferenceable(256) ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
  %7 = getelementptr inbounds nuw i8, ptr addrspace(4) %6, i64 12
  %8 = load i16, ptr addrspace(4) %7, align 4, !tbaa !13, !range !15
  %9 = zext nneg i16 %8 to i32
  %10 = mul i32 %5, %9
  %11 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
  %12 = add i32 %10, %11
  %13 = icmp slt i32 %12, %3
  br i1 %13, label %14, label %22

14:                                               ; preds = %4
  %15 = sext i32 %12 to i64
  %16 = getelementptr inbounds [4 x i8], ptr addrspace(1) %1, i64 %15
  %17 = getelementptr inbounds [4 x i8], ptr addrspace(1) %0, i64 %15
  %18 = load float, ptr addrspace(1) %17, align 4, !tbaa !16
  %19 = load float, ptr addrspace(1) %16, align 4, !tbaa !16
  %20 = fmul contract float %18, %19
  %21 = fadd contract float %20, 0.000000e+00
  br label %22

22:                                               ; preds = %4, %14
  %23 = phi float [ %21, %14 ], [ 0.000000e+00, %4 ]
  %24 = add nsw i32 %12, 1
  %25 = icmp slt i32 %24, %3
  br i1 %25, label %26, label %34

26:                                               ; preds = %22
  %27 = sext i32 %24 to i64
  %28 = getelementptr inbounds [4 x i8], ptr addrspace(1) %1, i64 %27
  %29 = getelementptr inbounds [4 x i8], ptr addrspace(1) %0, i64 %27
  %30 = load float, ptr addrspace(1) %29, align 4, !tbaa !16
  %31 = load float, ptr addrspace(1) %28, align 4, !tbaa !16
  %32 = fmul contract float %30, %31
  %33 = fadd contract float %23, %32
  br label %34

34:                                               ; preds = %26, %22
  %35 = phi float [ %33, %26 ], [ %23, %22 ]
  %36 = add nsw i32 %12, 2
  %37 = icmp slt i32 %36, %3
  br i1 %37, label %38, label %46

38:                                               ; preds = %34
  %39 = sext i32 %36 to i64
  %40 = getelementptr inbounds [4 x i8], ptr addrspace(1) %1, i64 %39
  %41 = getelementptr inbounds [4 x i8], ptr addrspace(1) %0, i64 %39
  %42 = load float, ptr addrspace(1) %41, align 4, !tbaa !16
  %43 = load float, ptr addrspace(1) %40, align 4, !tbaa !16
  %44 = fmul contract float %42, %43
  %45 = fadd contract float %35, %44
  br label %46

46:                                               ; preds = %38, %34
  %47 = phi float [ %45, %38 ], [ %35, %34 ]
  %48 = add nsw i32 %12, 3
  %49 = icmp slt i32 %48, %3
  br i1 %49, label %50, label %58

50:                                               ; preds = %46
  %51 = sext i32 %48 to i64
  %52 = getelementptr inbounds [4 x i8], ptr addrspace(1) %1, i64 %51
  %53 = getelementptr inbounds [4 x i8], ptr addrspace(1) %0, i64 %51
  %54 = load float, ptr addrspace(1) %53, align 4, !tbaa !16
  %55 = load float, ptr addrspace(1) %52, align 4, !tbaa !16
  %56 = fmul contract float %54, %55
  %57 = fadd contract float %47, %56
  br label %58

58:                                               ; preds = %50, %46
  %59 = phi float [ %57, %50 ], [ %47, %46 ]
  br i1 %13, label %60, label %63

60:                                               ; preds = %58
  %61 = sext i32 %12 to i64
  %62 = getelementptr inbounds [4 x i8], ptr addrspace(1) %2, i64 %61
  store float %59, ptr addrspace(1) %62, align 4, !tbaa !16
  br label %63

63:                                               ; preds = %60, %58
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef align 4 ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.x() #1

attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: readwrite) "amdgpu-flat-work-group-size"="1,1024" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1201" "uniform-work-group-size" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0, !1, !2}
!llvm.ident = !{!3}
!llvm.errno.tbaa = !{!4, !8}
!opencl.ocl.version = !{!12}

!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
!1 = !{i32 1, !"amdgpu_printf_kind", !"hostcall"}
!2 = !{i32 8, !"PIC Level", i32 2}
!3 = !{!"AMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git 43215c73116c407735c85a180d174f718798c328+PATCHED:2506c552d8428e2cc1778bef048b20f818e06bb3)"}
!4 = !{!5, !5, i64 0}
!5 = !{!"int", !6, i64 0}
!6 = !{!"omnipotent char", !7, i64 0}
!7 = !{!"Simple C++ TBAA"}
!8 = !{!9, !9, i64 0}
!9 = !{!"int", !10, i64 0}
!10 = !{!"omnipotent char", !11, i64 0}
!11 = !{!"Simple C/C++ TBAA"}
!12 = !{i32 2, i32 0}
!13 = !{!14, !14, i64 0}
!14 = !{!"short", !10, i64 0}
!15 = !{i16 1, i16 1025}
!16 = !{!17, !17, i64 0}
!17 = !{!"float", !6, i64 0}
