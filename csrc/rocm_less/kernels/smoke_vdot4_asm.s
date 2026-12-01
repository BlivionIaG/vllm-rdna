; SPDX-License-Identifier: Apache-2.0
; Pure AMDGPU RDNA2 (gfx1030) hand-written assembly kernel (zero HIP/C++).
; Computes out[i] = v_dot4c_i32_i8(a[i], b[i], 0) for i < n.
; Zero VGPR%4 bank conflicts: a -> v1 (bank 1), b -> v2 (bank 2), acc -> v4 (bank 0).
; Wave32, COV5.

	.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"
	.amdhsa_code_object_version 5
	.text
	.protected	smoke_vdot4_asm
	.globl	smoke_vdot4_asm
	.p2align	8
	.type	smoke_vdot4_asm,@function
smoke_vdot4_asm:
	; kernarg layout:
	;   0x00: const uint32_t* a
	;   0x08: const uint32_t* b
	;   0x10: int32_t*        out
	;   0x18: uint32_t        n
	;   0x20: COV5 hidden_block_count_x ..
	;   0x2c: COV5 hidden_group_size_x (uint16_t)
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_load_dwordx2 s[12:13], s[4:5], 0x10
	s_load_dword   s14, s[4:5], 0x18
	s_load_dword   s15, s[4:5], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s15, s15, 0xffff
	; gid = blockIdx.x (s6) * blockDim.x (s15) + threadIdx.x (v0)
	v_mad_u32_u24 v0, s6, s15, v0
	v_cmp_gt_u32_e32 vcc_lo, s14, v0
	s_and_saveexec_b32 s16, vcc_lo
	s_cbranch_execz .L_done
	; Byte offset = gid * 4 in v[6:7]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[6:7], 2, v[0:1]
	; Addr a -> v[8:9], Addr b -> v[10:11]
	v_add_co_u32 v8, vcc_lo, s8, v6
	v_add_co_ci_u32_e64 v9, null, s9, v7, vcc_lo
	v_add_co_u32 v10, vcc_lo, s10, v6
	v_add_co_ci_u32_e64 v11, null, s11, v7, vcc_lo
	global_load_dword v1, v[8:9], off
	global_load_dword v2, v[10:11], off
	v_mov_b32_e32 v4, 0
	; Addr out -> v[12:13]
	v_add_co_u32 v12, vcc_lo, s12, v6
	v_add_co_ci_u32_e64 v13, null, s13, v7, vcc_lo
	s_waitcnt vmcnt(0)
	v_dot4c_i32_i8 v4, v1, v2
	global_store_dword v[12:13], v4, off
.L_done:
	s_endpgm
.Lfunc_end0:
	.size	smoke_vdot4_asm, .Lfunc_end0-smoke_vdot4_asm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel smoke_vdot4_asm
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 16
		.amdhsa_next_free_sgpr 18
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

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
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .max_flat_workgroup_size: 256
    .name:           smoke_vdot4_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         smoke_vdot4_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1030
amdhsa.version:
  - 1
  - 2
...
	.end_amdgpu_metadata
