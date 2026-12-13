import { useEffect, useState } from "react";
import { AlertCircle, Play } from "lucide-react";
import { comparePatient, getPatients, explainPrediction } from "../services/api";
import PredictionExplanation from "../components/PredictionExplanation";

const CONFIGS = [
  ["CNV", "Methy", "miRNA", "mRNA"],
  ["Methy", "miRNA", "mRNA"],
  ["CNV", "Methy"],
  ["CNV"],
];

export default function MissingModalityAnalysis() {
  const [patients, setPatients] = useState([]);
  const [patientsLoading, setPatientsLoading] = useState(true);
  const [selectedId, setSelectedId] = useState("");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeConfigIdx, setActiveConfigIdx] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [xaiLoading, setXaiLoading] = useState(false);

  useEffect(() => {
    getPatients()
      .then((pts) => {
        setPatients(pts);
        if (pts.length > 0) setSelectedId(pts[0].patient_id);
      })
      .catch(() => setError("Unable to load held-out test patients. Verify the backend server is running."))
      .finally(() => setPatientsLoading(false));
  }, []);

  const runCompare = async () => {
    if (!selectedId) return;
    setError("");
    setLoading(true);
    setExplanation(null);
    setActiveConfigIdx(null);
    try {
      const res = await comparePatient(selectedId, CONFIGS);
      setData(res);
    } catch (e) {
      setError(e.response?.data?.detail || "Comparison request failed.");
    } finally {
      setLoading(false);
    }
  };

  const explainConfig = async (mods, idx) => {
    setError("");
    setActiveConfigIdx(idx);
    setXaiLoading(true);
    try {
      const exp = await explainPrediction(selectedId, mods);
      setExplanation(exp);
    } catch (e) {
      setError(e.response?.data?.detail || "Failed to generate XAI explanation for configuration.");
    } finally {
      setXaiLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#111111]">Missing-modality comparison</h1>
        <p className="mt-1 text-sm text-[#5f6368]">
          Evaluate prediction stability and confidence calibration for a single patient across progressive modality dropout scenarios.
        </p>
      </div>

      {error && (
        <div role="alert" className="flex items-center gap-2 p-3 bg-[#ffedea] border border-[#f5c2c0] text-[#831c1e] rounded-md text-sm">
          <AlertCircle className="w-4 h-4 shrink-0 text-[#c4242a]" />
          <span>{error}</span>
        </div>
      )}

      <div className="bg-white border border-[#e8e8e8] rounded-lg p-4 flex flex-col sm:flex-row sm:items-end gap-3">
        <div className="flex-1 max-w-md">
          <label htmlFor="compare-patient" className="block text-xs font-medium text-[#5f6368] mb-1.5">
            Held-out test patient
          </label>
          <select
            id="compare-patient"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            disabled={patientsLoading}
            className="w-full h-9 border border-[#d1d5db] bg-white rounded-md px-3 text-sm text-[#111111] disabled:bg-[#f4f5f6]"
          >
            {patientsLoading ? (
              <option>Loading patients...</option>
            ) : (
              patients.map((p) => (
                <option key={p.patient_id} value={p.patient_id}>
                  {p.patient_id} ({p.cancer_cohort})
                </option>
              ))
            )}
          </select>
        </div>
        <button
          type="button"
          onClick={runCompare}
          disabled={loading || patientsLoading || !selectedId}
          className="h-9 inline-flex items-center justify-center gap-2 px-4 bg-[#1d1f20] text-white rounded-md text-sm font-medium hover:bg-[#333638] disabled:opacity-50 transition-colors"
        >
          <Play className="w-3.5 h-3.5" />
          {loading ? "Comparing..." : "Compare configurations"}
        </button>
      </div>

      {loading ? (
        <div className="bg-white border border-[#e8e8e8] rounded-lg p-5 space-y-3">
          <div className="h-5 bg-[#f1f3f5] rounded w-1/3" />
          <div className="h-9 bg-[#f1f3f5] rounded" />
          <div className="h-9 bg-[#f1f3f5] rounded" />
          <div className="h-9 bg-[#f1f3f5] rounded" />
        </div>
      ) : !data ? (
        <div className="bg-white border border-dashed border-[#e5e7eb] rounded-lg p-10 text-center">
          <p className="text-sm font-medium text-[#111111]">Select a patient to run side-by-side modality ablation</p>
          <p className="text-xs text-[#5f6368] mt-1 max-w-md mx-auto">
            Compares All 4 Modalities, Drop CNV, CNV + Methy, and CNV-Only configurations on the same patient sample.
          </p>
        </div>
      ) : (
        <div className="bg-white border border-[#e8e8e8] rounded-lg p-5 overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4 pb-3 border-b border-[#f2f2f2] text-sm">
            <div className="text-[#5f6368]">
              Patient: <span className="font-medium text-[#111111] tabular-nums">{data.patient_id}</span>
            </div>
            <div className="text-[#5f6368]">
              Ground truth:{" "}
              <span className="font-medium text-[#04250e] bg-[#dcfae5] px-2 py-0.5 rounded text-xs">
                {data.ground_truth}
              </span>
            </div>
          </div>

          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-[#e5e7eb] text-xs text-[#5f6368]">
                <th className="py-2 pr-4 font-normal">Selected modalities</th>
                <th className="py-2 pr-4 font-normal">Mask</th>
                <th className="py-2 pr-4 font-normal">Predicted</th>
                <th className="py-2 pr-4 font-normal text-right">Top probability</th>
                <th className="py-2 pr-4 font-normal text-right">Latency (ms)</th>
                <th className="py-2 font-normal text-right">Explanation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#f2f2f2]">
              {data.comparisons.map((c, i) => {
                const topProb = Math.max(...Object.values(c.probabilities));
                const isMatch = c.predicted_class === data.ground_truth;
                const isSelected = activeConfigIdx === i;
                return (
                  <tr
                    key={i}
                    className={`transition-colors ${isSelected ? "bg-[#f4f5f6]" : "hover:bg-[#f9fafb]"}`}
                  >
                    <td className="py-3 pr-4 font-medium text-[#111111]">
                      {c.selected_modalities.join(", ")}
                    </td>
                    <td className="py-3 pr-4 tabular-nums text-xs text-[#5f6368]">
                      [{c.availability_mask.join(", ")}]
                    </td>
                    <td className="py-3 pr-4">
                      <span
                        className={`font-medium ${
                          isMatch ? "text-[#247b50]" : "text-[#c4242a]"
                        }`}
                      >
                        {c.predicted_class}
                      </span>
                    </td>
                    <td className="py-3 pr-4 text-right tabular-nums text-[#111111]">
                      {(topProb * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 text-right tabular-nums text-xs text-[#5f6368]">
                      {c.inference_time_ms}
                    </td>
                    <td className="py-3 text-right">
                      <button
                        type="button"
                        onClick={() => explainConfig(c.selected_modalities, i)}
                        disabled={xaiLoading}
                        className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                          isSelected
                            ? "bg-[#1d1f20] text-white"
                            : "bg-[#eeeeee] hover:bg-[#e2e4e6] text-[#111111]"
                        }`}
                      >
                        {isSelected && xaiLoading ? "Loading..." : "Explain"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <PredictionExplanation explanation={explanation} loading={xaiLoading} />
    </div>
  );
}
