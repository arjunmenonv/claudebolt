	s_clause 0x2
	s_load_b32 s2, s[0:1], 0x2c
	s_load_b32 s3, s[0:1], 0x18
	s_load_b128 s[4:7], s[0:1], 0x0
	v_mov_b32_e32 v2, 0
	s_wait_kmcnt 0x0
	s_and_b32 s2, s2, 0xffff
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_mad_co_u64_u32 v[0:1], null, ttmp9, s2, v[0:1]
	v_cmp_gt_i32_e32 vcc_lo, s3, v0
	v_ashrrev_i32_e32 v1, 31, v0
	s_and_saveexec_b32 s8, vcc_lo
	s_cbranch_execz .LBB0_2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_lshlrev_b64_e32 v[2:3], 2, v[0:1]
	v_add_co_u32 v4, s2, s4, v2
	s_wait_alu depctr_va_sdst(0)
	s_delay_alu instid0(VALU_DEP_2)
	v_add_co_ci_u32_e64 v5, null, s5, v3, s2
	v_add_co_u32 v2, s2, s6, v2
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v3, null, s7, v3, s2
	global_load_b32 v4, v[4:5], off
	global_load_b32 v2, v[2:3], off
	s_wait_loadcnt 0x0
	v_fma_f32 v2, v4, v2, 0
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v3, 1, v0
	s_mov_b32 s8, exec_lo
	s_delay_alu instid0(VALU_DEP_1)
	v_cmpx_gt_i32_e64 s3, v3
	s_cbranch_execz .LBB0_4
	v_lshlrev_b64_e32 v[3:4], 2, v[0:1]
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)
	v_add_co_u32 v5, s2, s4, v3
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v6, null, s5, v4, s2
	v_add_co_u32 v3, s2, s6, v3
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v4, null, s7, v4, s2
	global_load_b32 v5, v[5:6], off offset:4
	global_load_b32 v3, v[3:4], off offset:4
	s_wait_loadcnt 0x0
	v_fmac_f32_e32 v2, v5, v3
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v3, 2, v0
	s_mov_b32 s8, exec_lo
	s_delay_alu instid0(VALU_DEP_1)
	v_cmpx_gt_i32_e64 s3, v3
	s_cbranch_execz .LBB0_6
	v_lshlrev_b64_e32 v[3:4], 2, v[0:1]
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)
	v_add_co_u32 v5, s2, s4, v3
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v6, null, s5, v4, s2
	v_add_co_u32 v3, s2, s6, v3
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v4, null, s7, v4, s2
	global_load_b32 v5, v[5:6], off offset:8
	global_load_b32 v3, v[3:4], off offset:8
	s_wait_loadcnt 0x0
	v_fmac_f32_e32 v2, v5, v3
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v3, 3, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_cmp_gt_i32_e64 s2, s3, v3
	s_and_saveexec_b32 s3, s2
	s_cbranch_execnz .LBB0_9
	s_wait_alu depctr_sa_sdst(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_and_saveexec_b32 s2, vcc_lo
	s_cbranch_execnz .LBB0_10
	s_endpgm
	v_lshlrev_b64_e32 v[3:4], 2, v[0:1]
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)
	v_add_co_u32 v5, s2, s4, v3
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v6, null, s5, v4, s2
	v_add_co_u32 v3, s2, s6, v3
	s_wait_alu depctr_va_sdst(0)
	v_add_co_ci_u32_e64 v4, null, s7, v4, s2
	global_load_b32 v5, v[5:6], off offset:12
	global_load_b32 v3, v[3:4], off offset:12
	s_wait_loadcnt 0x0
	v_fmac_f32_e32 v2, v5, v3
	s_wait_alu depctr_sa_sdst(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_and_saveexec_b32 s2, vcc_lo
	s_cbranch_execz .LBB0_8
	s_load_b64 s[0:1], s[0:1], 0x10
	v_lshlrev_b64_e32 v[0:1], 2, v[0:1]
	s_wait_kmcnt 0x0
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_add_co_u32 v0, vcc_lo, s0, v0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo
	global_store_b32 v[0:1], v2, off
	s_endpgm
