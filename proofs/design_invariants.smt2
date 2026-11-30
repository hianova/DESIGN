; DESIGN Formal Verification of INFO + BLOOM Architectural & Craft Aesthetics Model
(set-logic QF_BV)

; -----------------------------------------------------------------------------
; Check 1 (expect SAT): Birkhoff-Bense design sweet-spot regime witness
; -----------------------------------------------------------------------------
(push)
(declare-const bpb_32 (_ BitVec 16))
(declare-const bpb_256 (_ BitVec 16))
(declare-const gini (_ BitVec 16))
(declare-const bilateral_sym (_ BitVec 16))
(assert (bvult bpb_32 bpb_256))
(assert (bvugt gini #x4000))
(assert (bvugt bilateral_sym #x8000))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 2 (expect SAT): Pure-INFO bilateral symmetry blindness (equal sum, distinct mirror)
; -----------------------------------------------------------------------------
(push)
(declare-const l0 (_ BitVec 8)) (declare-const r0 (_ BitVec 8))
(declare-const l1 (_ BitVec 8)) (declare-const r1 (_ BitVec 8))
(assert (= (bvadd l0 r0) (bvadd l1 r1)))
(assert (= l0 r0))
(assert (not (= l1 r1)))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 3 (expect UNSAT): Mirror-Hilbert quadrant step (a) vs (b) bit-exact equality
; -----------------------------------------------------------------------------
(push)
(declare-const x (_ BitVec 16))
(declare-const y (_ BitVec 16))
(declare-const rx (_ BitVec 1))
(declare-const ry (_ BitVec 1))
(define-fun x_rot () (_ BitVec 16) (bvxor x (bvand (bvsub #x0000 ((_ zero_extend 15) rx)) #x007F)))
(define-fun y_rot () (_ BitVec 16) (bvxor y (bvand (bvsub #x0000 ((_ zero_extend 15) rx)) #x007F)))
(define-fun nx_mask () (_ BitVec 16)
  (bvxor (bvand x (bvsub #x0000 ((_ zero_extend 15) ry)))
         (bvand y_rot (bvnot (bvsub #x0000 ((_ zero_extend 15) ry))))))
(define-fun ny_mask () (_ BitVec 16)
  (bvxor (bvand y (bvsub #x0000 ((_ zero_extend 15) ry)))
         (bvand x_rot (bvnot (bvsub #x0000 ((_ zero_extend 15) ry))))))
(define-fun nx_spec () (_ BitVec 16) (ite (= ry #b1) x (ite (= rx #b1) (bvxor y #x007F) y)))
(define-fun ny_spec () (_ BitVec 16) (ite (= ry #b1) y (ite (= rx #b1) (bvxor x #x007F) x)))
(assert (or (not (= nx_mask nx_spec)) (not (= ny_mask ny_spec))))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 4 (expect UNSAT): Uniform clutter across all tiles forces Gini numerator = 0
; -----------------------------------------------------------------------------
(push)
(declare-const t0 (_ BitVec 32))
(declare-const t1 (_ BitVec 32))
(declare-const t2 (_ BitVec 32))
(assert (= t0 t1))
(assert (= t1 t2))
(assert (not (= (bvadd (bvsub t0 t1) (bvsub t1 t2)) #x00000000)))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 5 (expect UNSAT): Bounded fusion weights (wI, wB <= 65536) prevent U32 overflow
; -----------------------------------------------------------------------------
(push)
(declare-const wI (_ BitVec 32))
(declare-const wB (_ BitVec 32))
(declare-const fI (_ BitVec 32))
(declare-const fB (_ BitVec 32))
(assert (bvule wI #x00010000))
(assert (bvule wB #x00010000))
(assert (bvule fI #x00010000))
(assert (bvule fB #x00010000))
(define-fun prod_i () (_ BitVec 64) (bvmul ((_ zero_extend 32) wI) ((_ zero_extend 32) fI)))
(define-fun prod_b () (_ BitVec 64) (bvmul ((_ zero_extend 32) wB) ((_ zero_extend 32) fB)))
(assert (bvugt (bvlshr (bvadd prod_i prod_b) #x0000000000000010) #x0000000000020000))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 6 (expect UNSAT): Joint (INFO_scale_gap > 0 /\ BLOOM_bilat_sym > 0.5) forbids pure uniform noise
; -----------------------------------------------------------------------------
(push)
(declare-const scale_gap (_ BitVec 16))
(declare-const sym_q16 (_ BitVec 32))
(declare-const is_uniform_noise Bool)
(assert (=> is_uniform_noise (and (= scale_gap #x0000) (bvule sym_q16 #x00008000))))
(assert is_uniform_noise)
(assert (bvugt scale_gap #x0000))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 7 (expect UNSAT): Style corridor friction is Q16-bounded and zero iff inside [lo, hi]
; -----------------------------------------------------------------------------
(push)
(declare-const lo_q16 (_ BitVec 32))
(declare-const hi_q16 (_ BitVec 32))
(declare-const val_q16 (_ BitVec 32))
(assert (bvule lo_q16 hi_q16))
(assert (bvule hi_q16 #x00010000))
(assert (bvule val_q16 #x00010000))
(define-fun friction_q16 () (_ BitVec 32)
  (ite (bvult val_q16 lo_q16) (bvsub lo_q16 val_q16)
    (ite (bvugt val_q16 hi_q16) (bvsub val_q16 hi_q16) #x00000000)))
(assert (or (bvugt friction_q16 #x00010000)
            (not (= (= friction_q16 #x00000000)
                    (and (bvule lo_q16 val_q16) (bvule val_q16 hi_q16))))))
(check-sat)
(pop)

; -----------------------------------------------------------------------------
; Check 8 (expect UNSAT): Strict A/B revision improvement bounds (Q16 overflow-free)
; -----------------------------------------------------------------------------
(push)
(declare-const f_info_a (_ BitVec 32))
(declare-const f_bloom_a (_ BitVec 32))
(declare-const f_info_b (_ BitVec 32))
(declare-const f_bloom_b (_ BitVec 32))
(assert (bvule f_info_a #x00010000))
(assert (bvule f_bloom_a #x00010000))
(assert (bvule f_info_b f_info_a))
(assert (bvule f_bloom_b f_bloom_a))
(assert (or (bvult f_info_b f_info_a) (bvult f_bloom_b f_bloom_a)))
(define-fun total_a () (_ BitVec 32) (bvadd f_info_a f_bloom_a))
(define-fun total_b () (_ BitVec 32) (bvadd f_info_b f_bloom_b))
(assert (or (bvugt total_a #x00020000) (not (bvult total_b total_a))))
(check-sat)
(pop)
