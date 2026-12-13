const PIPELINE_STAGES = [
  { title: "Omics inputs", detail: "CNV (500), Methy (500), miRNA (383), mRNA (500)" },
  { title: "Modality encoders", detail: "4 independent 2-layer MLPs (128 → 64) + LayerNorm" },
  { title: "Missingness masking", detail: "Binary masks zero latents; −1e9 pre-Softmax attention" },
  { title: "ConfidenceGatedFusion", detail: "Reliability estimators (64 → 32 → 1) weight modalities" },
  { title: "Cohort head", detail: "Shared linear classifier across BRCA, HNSC, LGG, THCA" },
];

export default function AboutModel() {
  return (
    <article className="w-full space-y-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-[#111111]">About MAMF-Net</h1>
        <p className="mt-2 text-sm text-[#5f6368] leading-relaxed max-w-[68ch]">
          MAMF-Net (Missing-Aware Multimodal Fusion Network) is a custom PyTorch architecture for
          missing-modality-aware cancer classification across four TCGA cohorts (BRCA, HNSC, LGG, THCA) using four
          molecular modalities (CNV, DNA methylation, miRNA, and mRNA).
        </p>
      </header>

      <section className="bg-white border border-[#e8e8e8] rounded-lg p-5">
        <h2 className="text-base font-medium text-[#111111] mb-4">Inference & fusion pipeline</h2>
        <div className="grid grid-cols-1 sm:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-[#f2f2f2] border border-[#e8e8e8] rounded-md">
          {PIPELINE_STAGES.map((stage) => (
            <div key={stage.title} className="p-3.5">
              <div className="text-xs font-medium text-[#111111]">{stage.title}</div>
              <p className="mt-1 text-xs text-[#5f6368] leading-relaxed">{stage.detail}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="bg-white border border-[#e8e8e8] rounded-lg p-5">
        <h2 className="text-base font-medium text-[#111111] mb-3">Architectural details</h2>
        <dl className="divide-y divide-[#f2f2f2] text-sm">
          <div className="py-3 grid grid-cols-1 sm:grid-cols-3 gap-2">
            <dt className="font-medium text-[#111111]">Modality encoders</dt>
            <dd className="sm:col-span-2 text-[#5f6368] leading-relaxed">
              Four independent 2-layer MLPs (input_dim → 128 → 64) with LayerNorm, ReLU activation, and Dropout(0.3).
            </dd>
          </div>
          <div className="py-3 grid grid-cols-1 sm:grid-cols-3 gap-2">
            <dt className="font-medium text-[#111111]">Missingness handling</dt>
            <dd className="sm:col-span-2 text-[#5f6368] leading-relaxed">
              Binary availability masks zero out missing latent representations and apply −1e9 attention masking before Softmax so absent modalities contribute zero weight.
            </dd>
          </div>
          <div className="py-3 grid grid-cols-1 sm:grid-cols-3 gap-2">
            <dt className="font-medium text-[#111111]">ConfidenceGatedFusion</dt>
            <dd className="sm:col-span-2 text-[#5f6368] leading-relaxed">
              Learned ModalityReliabilityEstimators (64 → 32 → 1) dynamically compute per-patient modality weights across available omics profiles.
            </dd>
          </div>
          <div className="py-3 grid grid-cols-1 sm:grid-cols-3 gap-2">
            <dt className="font-medium text-[#111111]">Scope & limitation</dt>
            <dd className="sm:col-span-2 text-[#5f6368] leading-relaxed">
              The current trained model predicts four TCGA cancer cohorts via a shared linear classification head rather than within-cancer molecular subtypes.
            </dd>
          </div>
        </dl>
      </section>
    </article>
  );
}
