inductive SamplerClass
  | exactMH
  | hmcNuts
  | adaptedGradient
  deriving Repr, DecidableEq

inductive DiagnosticField
  | presentNat : Nat -> DiagnosticField
  | missing
  | nonFinite
  deriving Repr, DecidableEq

inductive ReceiptCheck
  | verifiedMatch
  | digestMismatch
  | missingDigest
  | formatOnly
  deriving Repr, DecidableEq

inductive Partition
  | certified
  | quarantined
  deriving Repr, DecidableEq

structure Manifest where
  sampler : SamplerClass
  receipt : ReceiptCheck
  divergence : DiagnosticField
  nanGradient : DiagnosticField
  infGradient : DiagnosticField
  jitterZero : Bool
  coupledSharedKey : Bool
  varianceOnly : Bool
  deriving Repr

structure AuditDecision where
  partition : Partition
  approximateCrn : Bool
  exactMhIsolated : Bool
  deriving Repr

def receiptCertified (r : ReceiptCheck) : Bool :=
  match r with
  | .verifiedMatch => true
  | .digestMismatch => false
  | .missingDigest => false
  | .formatOnly => false

def diagnosticsCertified (d : DiagnosticField) : Bool :=
  match d with
  | .presentNat _ => true
  | .missing => false
  | .nonFinite => false

def auditManifest (m : Manifest) : AuditDecision :=
  let receiptOK := receiptCertified m.receipt
  let diagnosticsOK :=
    diagnosticsCertified m.divergence &&
    diagnosticsCertified m.nanGradient &&
    diagnosticsCertified m.infGradient
  let noUncertifiedMse := !m.varianceOnly
  let exactMhOK :=
    m.sampler != .exactMH || (m.jitterZero && !m.coupledSharedKey)
  let partition :=
    if receiptOK && diagnosticsOK && noUncertifiedMse && exactMhOK then
      .certified
    else
      .quarantined
  {
    partition := partition
    approximateCrn := m.coupledSharedKey && m.sampler != .exactMH
    exactMhIsolated :=
      m.sampler == .exactMH && m.jitterZero && !m.coupledSharedKey
  }

theorem no_format_only_certification (m : Manifest)
    (h : m.receipt = .formatOnly) :
    (auditManifest m).partition = .quarantined := by
  simp [auditManifest, h, receiptCertified]

theorem missing_diagnostics_quarantine
    (m : Manifest)
    (h : m.divergence = .missing) :
    (auditManifest m).partition = .quarantined := by
  simp [auditManifest, h, diagnosticsCertified, receiptCertified]

theorem exact_mh_isolation
    (m : Manifest)
    (hsampler : m.sampler = .exactMH)
    (hjitter : m.jitterZero = true)
    (hcoupled : m.coupledSharedKey = false) :
    (auditManifest m).exactMhIsolated = true := by
  simp [auditManifest, hsampler, hjitter, hcoupled]
