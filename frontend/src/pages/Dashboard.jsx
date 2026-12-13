import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import { getModelInfo, getPatients } from "../services/api";

const MODALITIES = [
  { name: "CNV", fullName: "Copy number variation", dims: 500, encoder: "500 → 128 → 64" },
  { name: "Methy", fullName: "DNA methylation", dims: 500, encoder: "500 → 128 → 64" },
  { name: "miRNA", fullName: "microRNA expression", dims: 383, encoder: "383 → 128 → 64" },
  { name: "mRNA", fullName: "mRNA transcriptomics", dims: 500, encoder: "500 → 128 → 64" },
];

const COHORTS = [
  { code: "BRCA", name: "Breast invasive carcinoma" },
  { code: "HNSC", name: "Head & neck squamous cell" },
  { code: "LGG", name: "Brain lower grade glioma" },
  { code: "THCA", name: "Thyroid carcinoma" },
];

export default function Dashboard() {
  const [info, setInfo] = useState(null);
  const [patientCount, setPatientCount] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.allSettled([getModelInfo(), getPatients()])
      .then(([infoRes, patRes]) => {
        if (infoRes.status === "fulfilled") setInfo(infoRes.value);
        if (patRes.status === "fulfilled") setPatientCount(patRes.value.length);
      })
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#111111]">MAMF-Net overview</h1>
          <p className="mt-1 text-sm text-[#5f6368] max-w-[68ch]">
            Missing-modality-aware multimodal cancer classification across four TCGA cohorts using CNV, DNA methylation, miRNA, and mRNA profiles.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Link
            to="/missing-modality"
            className="px-3.5 py-2 bg-white border border-[#d1d5db] text-[#111111] rounded-md text-sm font-medium hover:bg-[#f4f5f6] transition-colors"
          >
            Compare modalities
          </Link>
          <Link
            to="/testing"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-[#1d1f20] text-white rounded-md text-sm font-medium hover:bg-[#333638] transition-colors"
          >
            Run patient test <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
      </div>

      <section
        aria-label="Model summary"
        className="bg-white border border-[#e8e8e8] rounded-lg grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-[#f2f2f2]"
      >
        <div className="p-6">
          <div className="text-xs text-[#5f6368]">Held-out test patients</div>
          <div className="mt-1.5 text-[28px] leading-tight font-normal tabular-nums text-[#111111]">
            {loading ? "—" : patientCount ?? "—"}
          </div>
        </div>
        <div className="p-6">
          <div className="text-xs text-[#5f6368]">Molecular modalities</div>
          <div className="mt-1.5 text-[28px] leading-tight font-normal tabular-nums text-[#111111]">4</div>
        </div>
        <div className="p-6">
          <div className="text-xs text-[#5f6368]">Total input features</div>
          <div className="mt-1.5 text-[28px] leading-tight font-normal tabular-nums text-[#111111]">1,883</div>
        </div>
        <div className="p-6">
          <div className="text-xs text-[#5f6368]">Trainable parameters</div>
          <div className="mt-1.5 text-[28px] leading-tight font-normal tabular-nums text-[#111111]">
            {loading ? "—" : info?.num_parameters ? info.num_parameters.toLocaleString() : "—"}
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <section className="lg:col-span-7 bg-white border border-[#e8e8e8] rounded-lg p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-base font-medium text-[#111111]">Omics input specification</h2>
              <span className="text-xs text-[#5f6368] tabular-nums">4 encoders</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-[#e5e7eb] text-xs font-normal text-[#5f6368]">
                    <th className="py-2 pr-4 font-normal">Modality</th>
                    <th className="py-2 pr-4 font-normal">Biological signal</th>
                    <th className="py-2 pr-4 font-normal text-right">Features</th>
                    <th className="py-2 font-normal text-right">Encoder dims</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f2f2f2]">
                  {MODALITIES.map((m) => (
                    <tr key={m.name}>
                      <td className="py-3 pr-4 font-medium text-[#111111]">{m.name}</td>
                      <td className="py-3 pr-4 text-[#5f6368]">{m.fullName}</td>
                      <td className="py-3 pr-4 text-right tabular-nums text-[#111111]">{m.dims}</td>
                      <td className="py-3 text-right tabular-nums text-xs text-[#5f6368]">{m.encoder}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-[#f2f2f2] flex items-center justify-between text-xs text-[#5f6368]">
            <span>Missingness handling: binary availability mask + −1e9 pre-Softmax attention</span>
          </div>
        </section>

        <section className="lg:col-span-5 bg-white border border-[#e8e8e8] rounded-lg p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-medium text-[#111111] mb-3">Trained model contract</h2>
            {loading ? (
              <div className="space-y-2.5">
                <div className="h-5 bg-[#f1f3f5] rounded w-3/4" />
                <div className="h-5 bg-[#f1f3f5] rounded w-2/3" />
                <div className="h-5 bg-[#f1f3f5] rounded w-1/2" />
              </div>
            ) : (
              <dl className="divide-y divide-[#f2f2f2] text-sm">
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <dt className="text-[#5f6368]">Architecture</dt>
                  <dd className="font-medium text-[#111111]">{info?.model_name || "MAMF-Net"}</dd>
                </div>
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <dt className="text-[#5f6368]">Fusion module</dt>
                  <dd className="text-[#111111]">ConfidenceGatedFusion</dd>
                </div>
                <div className="py-2.5 flex items-center justify-between gap-4">
                  <dt className="text-[#5f6368]">Checkpoint</dt>
                  <dd className="text-xs text-[#111111] truncate max-w-[200px]" title={info?.checkpoint || "Unavailable"}>
                    {info?.checkpoint || "API offline"}
                  </dd>
                </div>
              </dl>
            )}

            <div className="mt-5 pt-4 border-t border-[#f2f2f2]">
              <h3 className="text-xs font-medium text-[#5f6368] mb-2.5">Target TCGA cohorts</h3>
              <div className="grid grid-cols-2 gap-2">
                {COHORTS.map((c) => (
                  <div key={c.code} className="rounded-md border border-[#e8e8e8] bg-[#f9fafb] px-3 py-2">
                    <div className="text-sm font-medium text-[#111111]">{c.code}</div>
                    <div className="text-xs text-[#5f6368] mt-0.5 leading-snug">{c.name}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      </div>

      <section
        aria-label="Workflows"
        className="bg-white border border-[#e8e8e8] rounded-lg grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-[#f2f2f2]"
      >
        <Link to="/testing" className="group p-6 hover:bg-[#f9fafb] transition-colors block">
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-[#111111]">Patient testing & upload</span>
            <ArrowRight className="w-4 h-4 text-[#5f6368] group-hover:text-[#111111] transition-colors" />
          </div>
          <p className="mt-1.5 text-xs text-[#5f6368] leading-relaxed">
            Run live inference on held-out patients with custom modality masks or upload preprocessed CSV profiles.
          </p>
        </Link>

        <Link to="/xai" className="group p-6 hover:bg-[#f9fafb] transition-colors block">
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-[#111111]">Explainable AI</span>
            <ArrowRight className="w-4 h-4 text-[#5f6368] group-hover:text-[#111111] transition-colors" />
          </div>
          <p className="mt-1.5 text-xs text-[#5f6368] leading-relaxed">
            Inspect ConfidenceGatedFusion weights, Integrated Gradients, and SHAP attributions per cohort.
          </p>
        </Link>

        <Link to="/evaluation" className="group p-6 hover:bg-[#f9fafb] transition-colors block">
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-[#111111]">Held-out evaluation</span>
            <ArrowRight className="w-4 h-4 text-[#5f6368] group-hover:text-[#111111] transition-colors" />
          </div>
          <p className="mt-1.5 text-xs text-[#5f6368] leading-relaxed">
            Review missingness degradation curves, ablation metrics, and global ANOVA F-score biomarkers.
          </p>
        </Link>
      </section>
    </div>
  );
}
