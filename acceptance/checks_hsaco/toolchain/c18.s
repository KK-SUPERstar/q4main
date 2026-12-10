	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:xnack-"
	.globl	_dot_kernel                     ; -- Begin function _dot_kernel
	.p2align	8
	.type	_dot_kernel,@function
_dot_kernel:                            ; @_dot_kernel
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; 
	.cfi_undefined 16
	.file	1 "/public/home/ac9nhstknb/q4main/acceptance/checks_hsaco" "hsaco_probe.py"
	.loc	1 267 26 prologue_end           ; hsaco_probe.py:267:26
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[14:15], s[4:5], 0x10
	s_load_dwordx2 s[16:17], s[4:5], 0x1c
	.loc	1 270 44                        ; hsaco_probe.py:270:44
	v_and_b32_e32 v1, 63, v0
	.loc	1 270 31 is_stmt 0              ; hsaco_probe.py:270:31
	v_lshl_or_b32 v9, s7, 6, v1
	.loc	1 269 44 is_stmt 1              ; hsaco_probe.py:269:44
	v_lshrrev_b32_e32 v23, 6, v0
	.loc	1 273 43                        ; hsaco_probe.py:273:43
	v_ashrrev_i32_e32 v10, 31, v9
	s_mov_b32 s7, 0
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_waitcnt lgkmcnt(0)
	s_cmp_gt_i32 s17, 0
	v_lshlrev_b32_e32 v25, 2, v0
	v_lshlrev_b32_e32 v21, 1, v0
	s_cbranch_scc1 .LBB0_2
; %bb.1:                                ; %.._crit_edge_crit_edge
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_lshlrev_b32_e32 v11, 2, v0
	s_mov_b64 s[4:5], 0
	s_branch .LBB0_3
.LBB0_2:
	.loc	1 0 60 is_stmt 0                ; hsaco_probe.py:0:60
	s_mov_b64 s[4:5], -1
                                        ; implicit-def: $sgpr7
                                        ; implicit-def: $vgpr11
.LBB0_3:                                ; %Flow129
	s_lshl_b32 s20, s6, 5
	v_and_b32_e32 v22, 0xc0, v0
	.loc	1 275 25 is_stmt 1              ; hsaco_probe.py:275:25
	s_and_b64 s[4:5], s[4:5], exec
	.loc	1 0 0 is_stmt 0                 ; hsaco_probe.py:0:0
	v_or_b32_e32 v24, 28, v23
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_cbranch_scc0 .LBB0_7
; %bb.4:                                ; %.lr.ph
	.loc	1 273 39 is_stmt 1              ; hsaco_probe.py:273:39
	v_mul_lo_u32 v1, v24, s16
	s_lshl_b32 s5, s16, 2
	.loc	1 273 21 is_stmt 0              ; hsaco_probe.py:273:21
	v_mov_b32_e32 v4, s3
	.loc	1 269 44 is_stmt 1              ; hsaco_probe.py:269:44
	v_lshrrev_b32_e32 v11, 5, v0
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_ashrrev_i32_e32 v2, 31, v1
	v_lshlrev_b64 v[2:3], 1, v[1:2]
	.loc	1 273 39 is_stmt 0              ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v1, s5, v1
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v26, vcc, s2, v2
	v_ashrrev_i32_e32 v2, 31, v1
	v_addc_co_u32_e32 v27, vcc, v4, v3, vcc
	v_lshlrev_b64 v[2:3], 1, v[1:2]
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v1, s5, v1
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v28, vcc, s2, v2
	v_ashrrev_i32_e32 v2, 31, v1
	v_addc_co_u32_e32 v29, vcc, v4, v3, vcc
	v_lshlrev_b64 v[2:3], 1, v[1:2]
	.loc	1 269 31 is_stmt 1              ; hsaco_probe.py:269:31
	v_or_b32_e32 v15, s20, v11
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v30, vcc, s2, v2
	v_addc_co_u32_e32 v31, vcc, v4, v3, vcc
	.loc	1 273 39 is_stmt 0              ; hsaco_probe.py:273:39
	v_mul_lo_u32 v3, v23, s16
	.loc	1 269 31 is_stmt 1              ; hsaco_probe.py:269:31
	v_or_b32_e32 v11, 24, v15
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_mul_lo_u32 v11, v11, s17
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_mov_b32_e32 v8, s3
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[3:4], 1, v[3:4]
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_ashrrev_i32_e32 v12, 31, v11
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v32, vcc, s2, v3
	v_addc_co_u32_e32 v33, vcc, v8, v4, vcc
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_lshlrev_b64 v[3:4], 1, v[11:12]
	v_mov_b32_e32 v8, s1
	v_add_co_u32_e32 v11, vcc, s0, v3
	.loc	1 272 50 is_stmt 0              ; hsaco_probe.py:272:50
	v_and_b32_e32 v3, 31, v0
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_addc_co_u32_e32 v4, vcc, v8, v4, vcc
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_lshlrev_b32_e32 v8, 1, v3
	.loc	1 269 31 is_stmt 1              ; hsaco_probe.py:269:31
	v_or_b32_e32 v3, 16, v15
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_mul_lo_u32 v3, v3, s17
	.loc	1 272 43 is_stmt 0              ; hsaco_probe.py:272:43
	v_add_co_u32_e32 v11, vcc, v11, v8
	v_addc_co_u32_e32 v12, vcc, 0, v4, vcc
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[13:14], 1, v[3:4]
	.loc	1 273 39 is_stmt 1              ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v1, s5, v1
	v_subrev_u32_e32 v5, s5, v1
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_mov_b32_e32 v4, s1
	v_add_co_u32_e32 v13, vcc, s0, v13
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v7, s5, v5
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_addc_co_u32_e32 v4, vcc, v4, v14, vcc
	.loc	1 272 39 is_stmt 0              ; hsaco_probe.py:272:39
	s_lshl_b32 s5, s17, 3
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_add_co_u32_e32 v13, vcc, v13, v8
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_subrev_u32_e32 v3, s5, v3
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_addc_co_u32_e32 v14, vcc, 0, v4, vcc
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[3:4], 1, v[3:4]
	v_mov_b32_e32 v16, s1
	v_add_co_u32_e32 v17, vcc, s0, v3
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_mul_lo_u32 v3, v15, s17
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_addc_co_u32_e32 v4, vcc, v16, v4, vcc
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_add_co_u32_e32 v15, vcc, v17, v8
	v_addc_co_u32_e32 v16, vcc, 0, v4, vcc
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[3:4], 1, v[3:4]
	v_mov_b32_e32 v17, s1
	v_add_co_u32_e32 v3, vcc, s0, v3
	v_addc_co_u32_e32 v4, vcc, v17, v4, vcc
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_add_co_u32_e32 v17, vcc, v3, v8
	v_lshrrev_b32_e32 v3, 3, v22
	.loc	1 273 21 is_stmt 1              ; hsaco_probe.py:273:21
	v_ashrrev_i32_e32 v2, 31, v1
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_addc_co_u32_e32 v18, vcc, 0, v4, vcc
	v_xor_b32_e32 v34, v21, v3
	v_and_b32_e32 v3, 15, v0
	v_and_b32_e32 v4, 56, v25
	v_and_b32_e32 v8, 48, v0
	v_lshrrev_b32_e32 v19, 1, v8
	v_lshl_or_b32 v4, v3, 6, v4
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	v_lshlrev_b64 v[1:2], 1, v[1:2]
	v_xor_b32_e32 v35, v4, v19
	v_lshlrev_b32_e32 v4, 5, v8
	v_lshlrev_b32_e32 v3, 1, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_ashrrev_i32_e32 v6, 31, v5
	v_add3_u32 v49, 0, v4, v3
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	v_mov_b32_e32 v3, s3
	v_add_co_u32_e32 v36, vcc, s2, v1
	v_addc_co_u32_e32 v37, vcc, v3, v2, vcc
	v_lshlrev_b64 v[1:2], 1, v[5:6]
	v_ashrrev_i32_e32 v8, 31, v7
	v_add_co_u32_e32 v38, vcc, s2, v1
	v_addc_co_u32_e32 v39, vcc, v3, v2, vcc
	v_or_b32_e32 v3, 4, v23
	v_mul_lo_u32 v3, s16, v3
	v_lshlrev_b64 v[1:2], 1, v[7:8]
	v_mov_b32_e32 v4, s3
	v_add_co_u32_e32 v40, vcc, s2, v1
	v_addc_co_u32_e32 v41, vcc, v4, v2, vcc
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[1:2], 1, v[3:4]
	.loc	1 280 28                        ; hsaco_probe.py:280:28
	s_lshl_b32 s4, s16, 5
	v_xor_b32_e32 v44, 0x220, v34
	v_xor_b32_e32 v45, 32, v35
	v_or_b32_e32 v46, 0x600, v21
	v_or_b32_e32 v47, 0xe00, v21
	v_lshrrev_b32_e32 v48, 1, v22
	s_ashr_i32 s5, s4, 31
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	v_lshlrev_b64 v[19:20], 1, v[9:10]
	v_mov_b32_e32 v3, s3
	v_add_co_u32_e32 v42, vcc, s2, v1
	v_mov_b32_e32 v1, 0
	s_mov_b32 s21, 0
	s_lshl_b64 s[18:19], s[4:5], 1
	v_addc_co_u32_e32 v43, vcc, v3, v2, vcc
	v_add_u32_e32 v44, 0, v44
	v_add_u32_e32 v45, 0, v45
	v_add_u32_e32 v46, 0, v46
	v_add_u32_e32 v47, 0, v47
	v_add_u32_e32 v48, v49, v48
	s_mov_b32 s22, 0x5040100
	v_mov_b32_e32 v2, v1
	v_mov_b32_e32 v3, v1
	v_mov_b32_e32 v4, v1
	v_mov_b32_e32 v5, v1
	v_mov_b32_e32 v6, v1
	v_mov_b32_e32 v7, v1
	v_mov_b32_e32 v8, v1
.LBB0_5:                                ; =>This Inner Loop Header: Depth=1
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_co_u32_e32 v49, vcc, v26, v19
	v_addc_co_u32_e32 v50, vcc, v27, v20, vcc
	v_add_co_u32_e32 v51, vcc, v28, v19
	v_addc_co_u32_e32 v52, vcc, v29, v20, vcc
	v_add_co_u32_e32 v53, vcc, v30, v19
	v_addc_co_u32_e32 v54, vcc, v31, v20, vcc
	v_add_co_u32_e32 v55, vcc, v36, v19
	v_addc_co_u32_e32 v56, vcc, v37, v20, vcc
	v_add_co_u32_e32 v57, vcc, v38, v19
	v_addc_co_u32_e32 v58, vcc, v39, v20, vcc
	v_add_co_u32_e32 v59, vcc, v40, v19
	v_addc_co_u32_e32 v60, vcc, v41, v20, vcc
	v_add_co_u32_e32 v61, vcc, v42, v19
	v_addc_co_u32_e32 v62, vcc, v43, v20, vcc
	v_add_co_u32_e32 v63, vcc, v32, v19
	v_addc_co_u32_e32 v64, vcc, v33, v20, vcc
	global_load_ushort v65, v[17:18], off
	global_load_ushort v66, v[15:16], off
	global_load_ushort v67, v[13:14], off
	global_load_ushort v68, v[11:12], off
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	global_load_ushort v63, v[63:64], off
	global_load_ushort v61, v[61:62], off
	global_load_ushort v59, v[59:60], off
	global_load_ushort v57, v[57:58], off
	global_load_ushort v58, v[55:56], off
	global_load_ushort v60, v[53:54], off
	global_load_ushort v62, v[51:52], off
	global_load_ushort v64, v[49:50], off
	.loc	1 279 18                        ; hsaco_probe.py:279:18
	v_add_co_u32_e32 v17, vcc, 64, v17
	v_addc_co_u32_e32 v18, vcc, 0, v18, vcc
	v_add_co_u32_e32 v15, vcc, 64, v15
	v_addc_co_u32_e32 v16, vcc, 0, v16, vcc
	v_add_co_u32_e32 v13, vcc, 64, v13
	v_addc_co_u32_e32 v14, vcc, 0, v14, vcc
	v_add_co_u32_e32 v11, vcc, 64, v11
	v_addc_co_u32_e32 v12, vcc, 0, v12, vcc
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_u32_e32 v69, 0, v34
	v_add_u32_e32 v70, 0, v35
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	v_add_u32_e32 v71, 0, v21
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	v_mov_b32_e32 v49, s19
	v_add_co_u32_e32 v28, vcc, s18, v28
	v_add_co_u32_e64 v30, s[0:1], s18, v30
	v_add_co_u32_e64 v36, s[2:3], s18, v36
	v_add_co_u32_e64 v38, s[4:5], s18, v38
	v_add_co_u32_e64 v40, s[6:7], s18, v40
	v_add_co_u32_e64 v42, s[8:9], s18, v42
	v_add_co_u32_e64 v32, s[10:11], s18, v32
	v_add_co_u32_e64 v26, s[12:13], s18, v26
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_barrier
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	v_addc_co_u32_e64 v27, s[12:13], v27, v49, s[12:13]
	v_addc_co_u32_e32 v29, vcc, v29, v49, vcc
	v_addc_co_u32_e64 v31, vcc, v31, v49, s[0:1]
	v_addc_co_u32_e64 v37, vcc, v37, v49, s[2:3]
	v_addc_co_u32_e64 v39, vcc, v39, v49, s[4:5]
	v_addc_co_u32_e64 v41, vcc, v41, v49, s[6:7]
	v_addc_co_u32_e64 v43, vcc, v43, v49, s[8:9]
	v_addc_co_u32_e64 v33, vcc, v33, v49, s[10:11]
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	ds_write_b16 v69, v65
	ds_write_b16 v69, v67 offset:1024
	ds_write_b16 v44, v66
	ds_write_b16 v44, v68 offset:1024
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read2st64_b64 v[49:52], v70 offset1:2
	ds_read2st64_b64 v[53:56], v45 offset1:2
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_write_b16 v71, v63
	ds_write_b16 v71, v61 offset:512
	ds_write_b16 v71, v59 offset:1024
	ds_write_b16 v46, v57
	ds_write_b16 v71, v58 offset:2048
	ds_write_b16 v71, v60 offset:2560
	ds_write_b16 v71, v62 offset:3072
	ds_write_b16 v47, v64
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_u16 v57, v48
	ds_read_u16 v59, v48 offset:128
	ds_read_u16 v58, v48 offset:256
	ds_read_u16 v60, v48 offset:384
	ds_read_u16 v61, v48 offset:2048
	ds_read_u16 v62, v48 offset:2304
	ds_read_u16 v63, v48 offset:2432
	ds_read_u16 v64, v48 offset:2176
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	s_waitcnt lgkmcnt(4)
	v_perm_b32 v58, v60, v58, s22
	v_perm_b32 v57, v59, v57, s22
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_add_i32 s21, s21, 32
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	s_waitcnt lgkmcnt(1)
	v_perm_b32 v60, v63, v62, s22
	s_waitcnt lgkmcnt(0)
	v_perm_b32 v59, v64, v61, s22
	v_mmac_f32_16x16x16_bf16 v[1:4], v[49:50], v[57:58], v[1:4]  
	v_mmac_f32_16x16x16_bf16 v[5:8], v[51:52], v[57:58], v[5:8]  
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_cmp_lt_i32 s21, s17
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	v_mmac_f32_16x16x16_bf16 v[1:4], v[53:54], v[59:60], v[1:4]  
	v_mmac_f32_16x16x16_bf16 v[5:8], v[55:56], v[59:60], v[5:8]  
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_cbranch_scc1 .LBB0_5
; %bb.6:                                ; %Flow
	.loc	1 0 25 is_stmt 0                ; hsaco_probe.py:0:25
	v_mov_b32_e32 v11, v25
	s_branch .LBB0_8
.LBB0_7:
	v_mov_b32_e32 v8, s7
	v_mov_b32_e32 v7, s7
	v_mov_b32_e32 v6, s7
	v_mov_b32_e32 v5, s7
	v_mov_b32_e32 v4, s7
	v_mov_b32_e32 v3, s7
	v_mov_b32_e32 v2, s7
	v_mov_b32_e32 v1, s7
.LBB0_8:                                ; %._crit_edge
	.loc	1 269 44 is_stmt 1              ; hsaco_probe.py:269:44
	v_or_b32_e32 v12, s20, v23
	.loc	1 269 31 is_stmt 0              ; hsaco_probe.py:269:31
	v_or_b32_e32 v15, 24, v12
	v_or_b32_e32 v17, 20, v12
	v_or_b32_e32 v19, 16, v12
	v_or_b32_e32 v18, 12, v12
	v_or_b32_e32 v16, 8, v12
	v_or_b32_e32 v14, 4, v12
	.loc	1 281 39 is_stmt 1              ; hsaco_probe.py:281:39
	v_mul_lo_u32 v12, v12, s16
	.loc	1 269 31                        ; hsaco_probe.py:269:31
	v_or_b32_e32 v13, s20, v24
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v14, v14, s16
	v_mul_lo_u32 v29, v13, s16
	.loc	1 281 21 is_stmt 0              ; hsaco_probe.py:281:21
	v_ashrrev_i32_e32 v13, 31, v12
	v_lshlrev_b64 v[12:13], 2, v[12:13]
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v16, v16, s16
	v_mul_lo_u32 v27, v15, s16
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_mov_b32_e32 v20, s15
	v_add_co_u32_e32 v31, vcc, s14, v12
	v_ashrrev_i32_e32 v15, 31, v14
	v_addc_co_u32_e32 v32, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[14:15]
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v18, v18, s16
	v_mul_lo_u32 v25, v17, s16
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_add_co_u32_e32 v14, vcc, s14, v12
	v_ashrrev_i32_e32 v17, 31, v16
	v_addc_co_u32_e32 v15, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[16:17]
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v23, v19, s16
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_add_co_u32_e32 v16, vcc, s14, v12
	v_ashrrev_i32_e32 v19, 31, v18
	v_addc_co_u32_e32 v17, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[18:19]
	v_ashrrev_i32_e32 v24, 31, v23
	v_add_co_u32_e32 v18, vcc, s14, v12
	v_addc_co_u32_e32 v19, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[23:24]
	v_ashrrev_i32_e32 v26, 31, v25
	v_add_co_u32_e32 v23, vcc, s14, v12
	v_addc_co_u32_e32 v24, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[25:26]
	v_ashrrev_i32_e32 v28, 31, v27
	v_add_co_u32_e32 v25, vcc, s14, v12
	v_addc_co_u32_e32 v26, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[27:28]
	v_ashrrev_i32_e32 v30, 31, v29
	v_add_co_u32_e32 v27, vcc, s14, v12
	v_addc_co_u32_e32 v28, vcc, v20, v13, vcc
	v_lshlrev_b64 v[12:13], 2, v[29:30]
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_add_co_u32_e32 v33, vcc, s14, v12
	v_addc_co_u32_e32 v20, vcc, v20, v13, vcc
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v12, vcc, v31, v9
	v_addc_co_u32_e32 v13, vcc, v32, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_lshlrev_b32_e32 v31, 11, v0
	v_bfe_i32 v32, v0, 3, 1
	v_lshlrev_b32_e32 v29, 7, v0
	v_and_b32_e32 v30, 0x800, v31
	v_and_b32_e32 v32, 0x440, v32
	s_movk_i32 s0, 0x1300
	v_and_or_b32 v22, v11, 24, v22
	v_and_b32_e32 v34, 32, v21
	v_and_or_b32 v29, v29, s0, v30
	v_xor_b32_e32 v22, v22, v32
	v_or3_b32 v22, v29, v34, v22
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v14, vcc, v14, v9
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_add_u32_e32 v32, 0, v22
	v_mov_b32_e32 v29, v1
	v_mov_b32_e32 v30, v5
	v_xad_u32 v1, v22, 8, 0
	v_mov_b32_e32 v5, v2
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v15, vcc, v15, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_write_b64 v32, v[29:30]
	ds_write_b64 v1, v[5:6]
	v_xad_u32 v1, v22, 16, 0
	v_mov_b32_e32 v6, v3
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v16, vcc, v16, v9
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	ds_write_b64 v1, v[6:7]
	v_xad_u32 v1, v22, 24, 0
	v_mov_b32_e32 v7, v4
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v17, vcc, v17, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	ds_write_b64 v1, v[7:8]
	v_lshlrev_b32_e32 v1, 5, v0
	v_bfe_i32 v0, v0, 7, 1
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v18, vcc, v18, v9
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_and_b32_e32 v1, 0x820, v1
	v_and_b32_e32 v3, 24, v21
	v_and_b32_e32 v0, 0x108, v0
	s_movk_i32 s0, 0x1000
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v19, vcc, v19, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_and_b32_e32 v2, 0xc0, v11
	v_xor_b32_e32 v0, v3, v0
	v_and_or_b32 v1, v31, s0, v1
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v23, vcc, v23, v9
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_or3_b32 v6, v1, v2, v0
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v24, vcc, v24, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_add_u32_e32 v0, 0, v6
	v_xor_b32_e32 v2, 0x210, v6
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v25, vcc, v25, v9
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b64 v[0:1], v0
	v_add_u32_e32 v2, 0, v2
	v_xor_b32_e32 v4, 0x440, v6
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v26, vcc, v26, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	ds_read_b64 v[2:3], v2
	v_add_u32_e32 v4, 0, v4
	v_xor_b32_e32 v6, 0x650, v6
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v27, vcc, v27, v9
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	ds_read_b64 v[4:5], v4
	v_add_u32_e32 v6, 0, v6
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v28, vcc, v28, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	ds_read_b64 v[6:7], v6
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v8, vcc, v33, v9
	v_addc_co_u32_e32 v9, vcc, v20, v10, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	s_waitcnt lgkmcnt(3)
	global_store_dword v[12:13], v0, off
	s_waitcnt lgkmcnt(2)
	global_store_dword v[14:15], v2, off
	s_waitcnt lgkmcnt(1)
	global_store_dword v[16:17], v4, off
	s_waitcnt lgkmcnt(0)
	global_store_dword v[18:19], v6, off
	global_store_dword v[23:24], v1, off
	global_store_dword v[25:26], v3, off
	global_store_dword v[27:28], v5, off
	global_store_dword v[8:9], v7, off
	.loc	1 281 4                         ; hsaco_probe.py:281:4
	s_endpgm
.Ltmp0:
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _dot_kernel
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 56
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 72
		.amdhsa_next_free_sgpr 23
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_reserve_xnack_mask 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_load_store_out_of_order 0
		.amdhsa_matrix_excp 0
		.amdhsa_cancellation_excp 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	_dot_kernel, .Lfunc_end0-_dot_kernel
	.cfi_endproc
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 2072
; NumSgprs: 25
; NumVgprs: 72
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 3
; VGPRBlocks: 17
; NumSGPRsForWavesPerEU: 25
; NumVGPRsForWavesPerEU: 72
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.debug_abbrev,"",@progbits
	.byte	1                               ; Abbreviation Code
	.byte	17                              ; DW_TAG_compile_unit
	.byte	0                               ; DW_CHILDREN_no
	.byte	37                              ; DW_AT_producer
	.byte	14                              ; DW_FORM_strp
	.byte	19                              ; DW_AT_language
	.byte	5                               ; DW_FORM_data2
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	16                              ; DW_AT_stmt_list
	.byte	23                              ; DW_FORM_sec_offset
	.byte	27                              ; DW_AT_comp_dir
	.byte	14                              ; DW_FORM_strp
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info,"",@progbits
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x1f DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
.Ldebug_info_end0:
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.asciz	"triton"                        ; string offset=0
.Linfo_string1:
	.asciz	"hsaco_probe.py"                ; string offset=7
.Linfo_string2:
	.asciz	"/public/home/ac9nhstknb/q4main/acceptance/checks_hsaco" ; string offset=22
	.ident	"clang version 17.0.0 (http://112.11.119.99:55080/dcutoolkit/driverruntime/llvm-project.git ff5bf917a679c83afe927af051a20b86fef7b07d)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _dot_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     25
    .sgpr_spill_count: 0
    .symbol:         _dot_kernel.kd
    .unfolded_args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     72
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line,"",@progbits
.Lline_table_start0:
