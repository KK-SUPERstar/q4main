	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:xnack-"
	.globl	_dot_kernel                     ; -- Begin function _dot_kernel
	.p2align	8
	.type	_dot_kernel,@function
_dot_kernel:                            ; @_dot_kernel
.Lfunc_begin0:
	.file	1 "/public/home/ac9nhstknb/q4main/acceptance/checks_hsaco" "hsaco_probe.py"
	.loc	1 264 0                         ; hsaco_probe.py:264:0
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x03, 0x30, 0x36, 0xe1 ; 
	.cfi_undefined 16
	s_mov_b64 s[36:37], s[6:7]
	s_mov_b64 s[38:39], s[4:5]
.Ltmp0:
	.loc	1 267 26 prologue_end           ; hsaco_probe.py:267:26
	s_load_dwordx4 s[4:7], s[6:7], 0x0
	s_load_dwordx2 s[44:45], s[36:37], 0x10
	s_load_dwordx2 s[46:47], s[36:37], 0x1c
	s_add_u32 flat_scratch_lo, s10, s15
	s_addc_u32 flat_scratch_hi, s11, 0
	v_mov_b32_e32 v56, v0
	s_add_u32 s0, s0, s15
	s_mov_b32 s40, s13
	.loc	1 270 44                        ; hsaco_probe.py:270:44
	v_and_b32_e32 v0, 63, v56
	s_addc_u32 s1, s1, 0
	.loc	1 270 31 is_stmt 0              ; hsaco_probe.py:270:31
	v_lshl_or_b32 v76, s40, 6, v0
	s_mov_b32 s33, s14
	s_mov_b32 s41, s12
	s_mov_b64 s[34:35], s[8:9]
	.loc	1 269 44 is_stmt 1              ; hsaco_probe.py:269:44
	v_lshrrev_b32_e32 v105, 6, v56
	.loc	1 273 43                        ; hsaco_probe.py:273:43
	v_ashrrev_i32_e32 v77, 31, v76
	s_mov_b32 s10, 0
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_waitcnt lgkmcnt(0)
	s_cmp_gt_i32 s47, 0
	v_lshlrev_b32_e32 v106, 2, v56
	v_lshlrev_b32_e32 v108, 1, v56
	s_mov_b32 s32, 0
	s_cbranch_scc1 .LBB0_2
; %bb.1:                                ; %.._crit_edge_crit_edge
	.loc	1 0 25 is_stmt 0                ; hsaco_probe.py:0:25
	s_mov_b64 s[8:9], 0
	s_branch .LBB0_3
.LBB0_2:
	s_mov_b64 s[8:9], -1
                                        ; implicit-def: $sgpr10
                                        ; implicit-def: $vgpr106
                                        ; implicit-def: $vgpr108
.LBB0_3:                                ; %Flow125
	s_lshl_b32 s52, s41, 5
	v_and_b32_e32 v104, 0xc0, v56
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_andn2_b64 vcc, exec, s[8:9]
	.loc	1 0 0                           ; hsaco_probe.py:0:0
	v_or_b32_e32 v107, 28, v105
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_cbranch_vccnz .LBB0_6
; %bb.4:                                ; %.lr.ph
	.loc	1 273 39 is_stmt 1              ; hsaco_probe.py:273:39
	v_mul_lo_u32 v3, v107, s46
	s_lshl_b32 s8, s46, 2
	.loc	1 273 21 is_stmt 0              ; hsaco_probe.py:273:21
	v_mov_b32_e32 v0, s7
	.loc	1 272 21 is_stmt 1              ; hsaco_probe.py:272:21
	v_mov_b32_e32 v9, s5
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[4:5], 1, v[3:4]
	.loc	1 273 39 is_stmt 0              ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v3, s8, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v109, vcc, s6, v4
	v_ashrrev_i32_e32 v4, 31, v3
	v_addc_co_u32_e32 v110, vcc, v0, v5, vcc
	v_lshlrev_b64 v[4:5], 1, v[3:4]
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v3, s8, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v111, vcc, s6, v4
	v_ashrrev_i32_e32 v4, 31, v3
	v_addc_co_u32_e32 v120, vcc, v0, v5, vcc
	v_lshlrev_b64 v[4:5], 1, v[3:4]
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v3, s8, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v121, vcc, s6, v4
	v_ashrrev_i32_e32 v4, 31, v3
	v_addc_co_u32_e32 v122, vcc, v0, v5, vcc
	v_lshlrev_b64 v[4:5], 1, v[3:4]
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v3, s8, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v123, vcc, s6, v4
	v_ashrrev_i32_e32 v4, 31, v3
	v_addc_co_u32_e32 v124, vcc, v0, v5, vcc
	v_lshlrev_b64 v[4:5], 1, v[3:4]
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v3, s8, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v125, vcc, s6, v4
	v_ashrrev_i32_e32 v4, 31, v3
	v_addc_co_u32_e32 v126, vcc, v0, v5, vcc
	v_lshlrev_b64 v[4:5], 1, v[3:4]
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_subrev_u32_e32 v3, s8, v3
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v127, vcc, s6, v4
	v_addc_co_u32_e32 v136, vcc, v0, v5, vcc
	.loc	1 273 39                        ; hsaco_probe.py:273:39
	v_mul_lo_u32 v5, v105, s46
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[3:4], 1, v[3:4]
	v_lshlrev_b32_e32 v106, 2, v56
	v_add_co_u32_e32 v137, vcc, s6, v3
	v_ashrrev_i32_e32 v6, 31, v5
	v_addc_co_u32_e32 v138, vcc, v0, v4, vcc
	v_lshlrev_b64 v[3:4], 1, v[5:6]
	.loc	1 269 44 is_stmt 1              ; hsaco_probe.py:269:44
	v_lshrrev_b32_e32 v5, 5, v56
	.loc	1 269 31 is_stmt 0              ; hsaco_probe.py:269:31
	v_or_b32_e32 v7, s52, v5
	v_or_b32_e32 v5, 24, v7
	.loc	1 272 39 is_stmt 1              ; hsaco_probe.py:272:39
	v_mul_lo_u32 v5, v5, s47
	.loc	1 273 21                        ; hsaco_probe.py:273:21
	v_add_co_u32_e32 v139, vcc, s6, v3
	v_addc_co_u32_e32 v140, vcc, v0, v4, vcc
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_ashrrev_i32_e32 v6, 31, v5
	v_lshlrev_b64 v[3:4], 1, v[5:6]
	.loc	1 269 31                        ; hsaco_probe.py:269:31
	v_or_b32_e32 v5, 16, v7
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_mul_lo_u32 v5, v5, s47
	.loc	1 272 21 is_stmt 0              ; hsaco_probe.py:272:21
	v_mov_b32_e32 v0, s5
	v_add_co_u32_e32 v8, vcc, s4, v3
	v_ashrrev_i32_e32 v6, 31, v5
	v_addc_co_u32_e32 v0, vcc, v0, v4, vcc
	v_lshlrev_b64 v[3:4], 1, v[5:6]
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	s_lshl_b32 s6, s47, 3
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_add_co_u32_e32 v10, vcc, s4, v3
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_subrev_u32_e32 v3, s6, v5
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_addc_co_u32_e32 v9, vcc, v9, v4, vcc
	v_ashrrev_i32_e32 v4, 31, v3
	.loc	1 272 39                        ; hsaco_probe.py:272:39
	v_mul_lo_u32 v5, v7, s47
	.loc	1 272 21                        ; hsaco_probe.py:272:21
	v_lshlrev_b64 v[3:4], 1, v[3:4]
	v_mov_b32_e32 v6, s5
	v_add_co_u32_e32 v7, vcc, s4, v3
	v_addc_co_u32_e32 v11, vcc, v6, v4, vcc
	v_ashrrev_i32_e32 v6, 31, v5
	v_lshlrev_b64 v[3:4], 1, v[5:6]
	v_mov_b32_e32 v5, s5
	v_add_co_u32_e32 v3, vcc, s4, v3
	v_addc_co_u32_e32 v4, vcc, v5, v4, vcc
	.loc	1 272 50                        ; hsaco_probe.py:272:50
	v_and_b32_e32 v5, 31, v56
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_lshlrev_b32_e32 v5, 1, v5
	v_add_co_u32_e32 v78, vcc, v8, v5
	v_addc_co_u32_e32 v79, vcc, 0, v0, vcc
	v_add_co_u32_e32 v88, vcc, v10, v5
	v_addc_co_u32_e32 v89, vcc, 0, v9, vcc
	v_add_co_u32_e32 v90, vcc, v7, v5
	v_addc_co_u32_e32 v91, vcc, 0, v11, vcc
	v_add_co_u32_e32 v92, vcc, v3, v5
	v_addc_co_u32_e32 v93, vcc, 0, v4, vcc
	v_and_b32_e32 v0, 15, v56
	v_and_b32_e32 v3, 56, v106
	v_and_b32_e32 v4, 48, v56
	v_lshl_or_b32 v3, v0, 6, v3
	v_lshrrev_b32_e32 v5, 1, v4
	v_xor_b32_e32 v141, v3, v5
	v_lshlrev_b32_e32 v3, 5, v4
	v_lshlrev_b32_e32 v0, 1, v0
	v_add3_u32 v0, 0, v3, v0
	v_lshrrev_b32_e32 v3, 1, v104
	.loc	1 280 28 is_stmt 1              ; hsaco_probe.py:280:28
	s_lshl_b32 s4, s46, 5
	v_add_u32_e32 v142, v0, v3
	v_lshlrev_b32_e32 v0, 20, v2
	v_lshlrev_b32_e32 v1, 10, v1
	s_ashr_i32 s5, s4, 31
	v_or3_b32 v57, v56, v1, v0
	v_lshlrev_b32_e32 v108, 1, v56
	v_lshrrev_b32_e32 v0, 3, v104
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_lshl_b64 s[48:49], s[4:5], 1
	v_xor_b32_e32 v143, v108, v0
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, llvm.hcu.mmac.f32.16x16x16.bf16@gotpcrel32@lo+4
	s_addc_u32 s5, s5, llvm.hcu.mmac.f32.16x16x16.bf16@gotpcrel32@hi+12
	v_xor_b32_e32 v0, 0x220, v143
	s_load_dwordx2 s[50:51], s[4:5], 0x0
	v_add_u32_e32 v152, 0, v0
	v_xor_b32_e32 v0, 32, v141
	v_add_u32_e32 v153, 0, v0
	v_or_b32_e32 v0, 0x600, v108
	v_add_u32_e32 v154, 0, v0
	v_or_b32_e32 v0, 0xe00, v108
	v_lshlrev_b64 v[94:95], 1, v[76:77]
	s_mov_b32 s53, 0
	v_add_u32_e32 v155, 0, v0
	s_mov_b32 s54, 0x5040100
	.loc	1 272 43                        ; hsaco_probe.py:272:43
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v40, 0
	v_mov_b32_e32 v41, 0
.LBB0_5:                                ; =>This Inner Loop Header: Depth=1
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_co_u32_e32 v0, vcc, v109, v94
	v_addc_co_u32_e32 v1, vcc, v110, v95, vcc
	v_add_co_u32_e32 v2, vcc, v121, v94
	v_addc_co_u32_e32 v3, vcc, v122, v95, vcc
	v_add_co_u32_e32 v4, vcc, v127, v94
	v_addc_co_u32_e32 v5, vcc, v136, v95, vcc
	v_add_co_u32_e32 v6, vcc, v139, v94
	v_addc_co_u32_e32 v7, vcc, v140, v95, vcc
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	global_load_ushort v8, v[6:7], off
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_co_u32_e32 v6, vcc, v137, v94
	v_addc_co_u32_e32 v7, vcc, v138, v95, vcc
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	global_load_ushort v6, v[6:7], off
	global_load_ushort v7, v[4:5], off
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	global_load_ushort v9, v[92:93], off
	global_load_ushort v10, v[88:89], off
	global_load_ushort v11, v[90:91], off
	global_load_ushort v12, v[78:79], off
	v_add_co_u32_e32 v4, vcc, v125, v94
	v_addc_co_u32_e32 v5, vcc, v126, v95, vcc
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	global_load_ushort v13, v[4:5], off
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_co_u32_e32 v4, vcc, v123, v94
	v_addc_co_u32_e32 v5, vcc, v124, v95, vcc
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	global_load_ushort v4, v[4:5], off
	global_load_ushort v5, v[2:3], off
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_co_u32_e32 v2, vcc, v111, v94
	v_addc_co_u32_e32 v3, vcc, v120, v95, vcc
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	global_load_ushort v2, v[2:3], off
	global_load_ushort v0, v[0:1], off
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	v_add_u32_e32 v1, 0, v143
	v_add_u32_e32 v3, 0, v141
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_barrier
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	v_add_u32_e32 v14, 0, v108
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	s_add_u32 s42, s36, 56
	s_addc_u32 s43, s37, 0
	s_mov_b64 s[4:5], s[38:39]
	s_mov_b64 s[10:11], s[34:35]
	s_mov_b32 s12, s41
	s_mov_b32 s13, s40
	s_mov_b32 s14, s33
	s_mov_b64 s[8:9], s[42:43]
	v_mov_b32_e32 v31, v57
	.loc	1 276 20                        ; hsaco_probe.py:276:20
	ds_write_b16 v1, v9
	ds_write_b16 v1, v10 offset:1024
	ds_write_b16 v152, v11
	ds_write_b16 v152, v12 offset:1024
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read2st64_b64 v[58:61], v3 offset1:2
	ds_read2st64_b64 v[72:75], v153 offset1:2
	.loc	1 277 20                        ; hsaco_probe.py:277:20
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_write_b16 v14, v8
	ds_write_b16 v14, v6 offset:512
	ds_write_b16 v14, v7 offset:1024
	ds_write_b16 v154, v13
	ds_write_b16 v14, v4 offset:2048
	ds_write_b16 v14, v5 offset:2560
	ds_write_b16 v14, v2 offset:3072
	ds_write_b16 v155, v0
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_u16 v0, v142
	ds_read_u16 v1, v142 offset:128
	ds_read_u16 v2, v142 offset:256
	ds_read_u16 v3, v142 offset:384
	ds_read_u16 v156, v142 offset:2048
	ds_read_u16 v157, v142 offset:2176
	ds_read_u16 v158, v142 offset:2304
	ds_read_u16 v159, v142 offset:2432
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	s_waitcnt lgkmcnt(6)
	v_perm_b32 v62, v1, v0, s54
	s_waitcnt lgkmcnt(4)
	v_perm_b32 v63, v3, v2, s54
	v_mov_b32_e32 v0, v58
	v_mov_b32_e32 v1, v59
	v_mov_b32_e32 v2, v62
	v_mov_b32_e32 v3, v63
	v_mov_b32_e32 v4, v44
	v_mov_b32_e32 v5, v46
	v_mov_b32_e32 v6, v42
	v_mov_b32_e32 v7, v40
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v9, 0
	s_swappc_b64 s[30:31], s[50:51]
	v_perm_b32 v58, v157, v156, s54
	v_perm_b32 v59, v159, v158, s54
	v_mov_b32_e32 v4, v0
	v_mov_b32_e32 v5, v1
	v_mov_b32_e32 v6, v2
	v_mov_b32_e32 v7, v3
	s_mov_b64 s[4:5], s[38:39]
	s_mov_b64 s[8:9], s[42:43]
	s_mov_b64 s[10:11], s[34:35]
	s_mov_b32 s12, s41
	s_mov_b32 s13, s40
	s_mov_b32 s14, s33
	v_mov_b32_e32 v31, v57
	v_mov_b32_e32 v0, v72
	v_mov_b32_e32 v1, v73
	v_mov_b32_e32 v2, v58
	v_mov_b32_e32 v3, v59
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v9, 0
	s_swappc_b64 s[30:31], s[50:51]
	v_mov_b32_e32 v44, v0
	v_mov_b32_e32 v46, v1
	v_mov_b32_e32 v42, v2
	v_mov_b32_e32 v40, v3
	s_mov_b64 s[4:5], s[38:39]
	s_mov_b64 s[8:9], s[42:43]
	s_mov_b64 s[10:11], s[34:35]
	s_mov_b32 s12, s41
	s_mov_b32 s13, s40
	s_mov_b32 s14, s33
	v_mov_b32_e32 v31, v57
	v_mov_b32_e32 v0, v60
	v_mov_b32_e32 v1, v61
	v_mov_b32_e32 v2, v62
	v_mov_b32_e32 v3, v63
	v_mov_b32_e32 v4, v45
	v_mov_b32_e32 v5, v47
	v_mov_b32_e32 v6, v43
	v_mov_b32_e32 v7, v41
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v9, 0
	s_swappc_b64 s[30:31], s[50:51]
	v_mov_b32_e32 v4, v0
	v_mov_b32_e32 v5, v1
	v_mov_b32_e32 v6, v2
	v_mov_b32_e32 v7, v3
	s_mov_b64 s[4:5], s[38:39]
	s_mov_b64 s[8:9], s[42:43]
	s_mov_b64 s[10:11], s[34:35]
	s_mov_b32 s12, s41
	s_mov_b32 s13, s40
	s_mov_b32 s14, s33
	v_mov_b32_e32 v31, v57
	v_mov_b32_e32 v0, v74
	v_mov_b32_e32 v1, v75
	v_mov_b32_e32 v2, v58
	v_mov_b32_e32 v3, v59
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v9, 0
	s_swappc_b64 s[30:31], s[50:51]
	.loc	1 279 18                        ; hsaco_probe.py:279:18
	v_add_co_u32_e32 v92, vcc, 64, v92
	v_addc_co_u32_e32 v93, vcc, 0, v93, vcc
	v_add_co_u32_e32 v90, vcc, 64, v90
	v_addc_co_u32_e32 v91, vcc, 0, v91, vcc
	v_add_co_u32_e32 v88, vcc, 64, v88
	v_addc_co_u32_e32 v89, vcc, 0, v89, vcc
	v_add_co_u32_e32 v78, vcc, 64, v78
	v_addc_co_u32_e32 v79, vcc, 0, v79, vcc
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	v_mov_b32_e32 v45, v0
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	v_mov_b32_e32 v0, s49
	v_add_co_u32_e32 v109, vcc, s48, v109
	v_addc_co_u32_e32 v110, vcc, v110, v0, vcc
	v_add_co_u32_e32 v111, vcc, s48, v111
	v_addc_co_u32_e32 v120, vcc, v120, v0, vcc
	v_add_co_u32_e32 v121, vcc, s48, v121
	v_addc_co_u32_e32 v122, vcc, v122, v0, vcc
	v_add_co_u32_e32 v123, vcc, s48, v123
	v_addc_co_u32_e32 v124, vcc, v124, v0, vcc
	v_add_co_u32_e32 v125, vcc, s48, v125
	v_addc_co_u32_e32 v126, vcc, v126, v0, vcc
	v_add_co_u32_e32 v127, vcc, s48, v127
	v_addc_co_u32_e32 v136, vcc, v136, v0, vcc
	v_add_co_u32_e32 v137, vcc, s48, v137
	v_addc_co_u32_e32 v138, vcc, v138, v0, vcc
	s_add_i32 s53, s53, 32
	v_add_co_u32_e32 v139, vcc, s48, v139
	.loc	1 278 25                        ; hsaco_probe.py:278:25
	v_mov_b32_e32 v47, v1
	v_mov_b32_e32 v43, v2
	v_mov_b32_e32 v41, v3
	.loc	1 275 25                        ; hsaco_probe.py:275:25
	s_cmp_lt_i32 s53, s47
	v_addc_co_u32_e32 v140, vcc, v140, v0, vcc
	s_cbranch_scc1 .LBB0_5
	s_branch .LBB0_7
.LBB0_6:
	.loc	1 0 25 is_stmt 0                ; hsaco_probe.py:0:25
	v_mov_b32_e32 v41, s10
	v_mov_b32_e32 v43, s10
	v_mov_b32_e32 v47, s10
	v_mov_b32_e32 v45, s10
	v_mov_b32_e32 v40, s10
	v_mov_b32_e32 v42, s10
	v_mov_b32_e32 v46, s10
	v_mov_b32_e32 v44, s10
.LBB0_7:                                ; %._crit_edge
	.loc	1 269 44 is_stmt 1              ; hsaco_probe.py:269:44
	v_or_b32_e32 v0, s52, v105
	.loc	1 269 31 is_stmt 0              ; hsaco_probe.py:269:31
	v_or_b32_e32 v3, 24, v0
	v_or_b32_e32 v5, 20, v0
	v_or_b32_e32 v7, 16, v0
	v_or_b32_e32 v6, 12, v0
	v_or_b32_e32 v4, 8, v0
	v_or_b32_e32 v2, 4, v0
	.loc	1 281 39 is_stmt 1              ; hsaco_probe.py:281:39
	v_mul_lo_u32 v0, v0, s46
	.loc	1 269 31                        ; hsaco_probe.py:269:31
	v_or_b32_e32 v1, s52, v107
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v2, v2, s46
	v_mul_lo_u32 v14, v1, s46
	.loc	1 281 21 is_stmt 0              ; hsaco_probe.py:281:21
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v4, v4, s46
	v_mul_lo_u32 v12, v3, s46
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_mov_b32_e32 v16, s45
	v_add_co_u32_e32 v17, vcc, s44, v0
	v_ashrrev_i32_e32 v3, 31, v2
	v_addc_co_u32_e32 v18, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v6, v6, s46
	v_mul_lo_u32 v10, v5, s46
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_add_co_u32_e32 v19, vcc, s44, v0
	v_ashrrev_i32_e32 v5, 31, v4
	v_addc_co_u32_e32 v20, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[4:5]
	.loc	1 281 39                        ; hsaco_probe.py:281:39
	v_mul_lo_u32 v8, v7, s46
	.loc	1 281 21                        ; hsaco_probe.py:281:21
	v_add_co_u32_e32 v21, vcc, s44, v0
	v_ashrrev_i32_e32 v7, 31, v6
	v_addc_co_u32_e32 v22, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[6:7]
	v_ashrrev_i32_e32 v9, 31, v8
	v_add_co_u32_e32 v23, vcc, s44, v0
	v_addc_co_u32_e32 v24, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[8:9]
	v_ashrrev_i32_e32 v11, 31, v10
	v_add_co_u32_e32 v25, vcc, s44, v0
	v_addc_co_u32_e32 v26, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[10:11]
	v_ashrrev_i32_e32 v13, 31, v12
	v_add_co_u32_e32 v27, vcc, s44, v0
	v_addc_co_u32_e32 v28, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[12:13]
	v_ashrrev_i32_e32 v15, 31, v14
	v_add_co_u32_e32 v29, vcc, s44, v0
	v_addc_co_u32_e32 v30, vcc, v16, v1, vcc
	v_lshlrev_b64 v[0:1], 2, v[14:15]
	s_movk_i32 s4, 0x1300
	v_add_co_u32_e32 v31, vcc, s44, v0
	v_addc_co_u32_e32 v32, vcc, v16, v1, vcc
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_lshlrev_b64 v[0:1], 2, v[76:77]
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_lshlrev_b32_e32 v16, 7, v56
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v2, vcc, v17, v0
	v_addc_co_u32_e32 v3, vcc, v18, v1, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_lshlrev_b32_e32 v17, 11, v56
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v4, vcc, v19, v0
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_and_b32_e32 v18, 0x800, v17
	v_bfe_i32 v19, v56, 3, 1
	v_and_b32_e32 v19, 0x440, v19
	v_and_or_b32 v16, v16, s4, v18
	v_and_or_b32 v18, v106, 24, v104
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v5, vcc, v20, v1, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_and_b32_e32 v20, 32, v108
	v_xor_b32_e32 v18, v18, v19
	v_or3_b32 v16, v16, v20, v18
	v_add_u32_e32 v18, 0, v16
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_write_b64 v18, v[44:45]
	v_xad_u32 v18, v16, 8, 0
	ds_write_b64 v18, v[46:47]
	v_xad_u32 v18, v16, 16, 0
	v_xad_u32 v16, v16, 24, 0
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v6, vcc, v21, v0
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	ds_write_b64 v18, v[42:43]
	ds_write_b64 v16, v[40:41]
	v_lshlrev_b32_e32 v16, 5, v56
	v_bfe_i32 v20, v56, 7, 1
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v7, vcc, v22, v1, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_and_b32_e32 v16, 0x820, v16
	v_and_b32_e32 v19, 24, v108
	v_and_b32_e32 v20, 0x108, v20
	s_movk_i32 s4, 0x1000
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v8, vcc, v23, v0
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_and_b32_e32 v18, 0xc0, v106
	v_xor_b32_e32 v19, v19, v20
	v_and_or_b32 v16, v17, s4, v16
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v9, vcc, v24, v1, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_or3_b32 v16, v16, v18, v19
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v10, vcc, v25, v0
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_add_u32_e32 v17, 0, v16
	v_xor_b32_e32 v18, 0x210, v16
	v_xor_b32_e32 v19, 0x440, v16
	v_xor_b32_e32 v16, 0x650, v16
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v11, vcc, v26, v1, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	v_add_u32_e32 v18, 0, v18
	v_add_u32_e32 v20, 0, v19
	v_add_u32_e32 v22, 0, v16
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_add_co_u32_e32 v12, vcc, v27, v0
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_read_b64 v[16:17], v17
	ds_read_b64 v[18:19], v18
	ds_read_b64 v[20:21], v20
	ds_read_b64 v[22:23], v22
	.loc	1 281 43                        ; hsaco_probe.py:281:43
	v_addc_co_u32_e32 v13, vcc, v28, v1, vcc
	v_add_co_u32_e32 v14, vcc, v29, v0
	v_addc_co_u32_e32 v15, vcc, v30, v1, vcc
	v_add_co_u32_e32 v0, vcc, v31, v0
	v_addc_co_u32_e32 v1, vcc, v32, v1, vcc
	.loc	1 281 60                        ; hsaco_probe.py:281:60
	s_waitcnt lgkmcnt(3)
	global_store_dword v[2:3], v16, off
	s_waitcnt lgkmcnt(2)
	global_store_dword v[4:5], v18, off
	s_waitcnt lgkmcnt(1)
	global_store_dword v[6:7], v20, off
	s_waitcnt lgkmcnt(0)
	global_store_dword v[8:9], v22, off
	global_store_dword v[10:11], v17, off
	global_store_dword v[12:13], v19, off
	global_store_dword v[14:15], v21, off
	global_store_dword v[0:1], v23, off
	.loc	1 281 4                         ; hsaco_probe.py:281:4
	s_endpgm
.Ltmp1:
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _dot_kernel
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 312
		.amdhsa_user_sgpr_count 12
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 1
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 1
		.amdhsa_user_sgpr_flat_scratch_init 1
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 160
		.amdhsa_next_free_sgpr 55
		.amdhsa_reserve_xnack_mask 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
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
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 2360
; NumSgprs: 61
; NumVgprs: 160
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 7
; VGPRBlocks: 39
; NumSGPRsForWavesPerEU: 61
; NumVGPRsForWavesPerEU: 160
; Occupancy: 1
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 12
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
	.section	.debug_abbrev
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
	.ascii	"\211|"                         ; DW_AT_LLVM_augmentation
	.byte	14                              ; DW_FORM_strp
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x23 DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
	.long	.Linfo_string3                  ; DW_AT_LLVM_augmentation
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
.Linfo_string3:
	.asciz	"[llvm:v0.0]"                   ; string offset=77
	.section	".note.GNU-stack"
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
      - .offset:         56
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         60
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         64
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         68
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         70
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         72
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         74
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         76
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         78
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         96
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         104
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         112
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         120
        .size:           2
        .value_kind:     hidden_grid_dims
      - .offset:         136
        .size:           8
        .value_kind:     hidden_hostcall_buffer
      - .offset:         144
        .size:           8
        .value_kind:     hidden_multigrid_sync_arg
      - .offset:         152
        .size:           8
        .value_kind:     hidden_heap_v1
      - .offset:         160
        .size:           8
        .value_kind:     hidden_default_queue
      - .offset:         256
        .size:           8
        .value_kind:     hidden_queue_ptr
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 312
    .max_flat_workgroup_size: 256
    .name:           _dot_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     61
    .sgpr_spill_count: 0
    .symbol:         _dot_kernel.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: true
    .vgpr_count:     160
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line
.Lline_table_start0:
