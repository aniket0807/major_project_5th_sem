import { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, ReferenceLine, CartesianGrid } from "recharts";
import { AlertCircle, Sparkles } from "lucide-react";
import { getPatients, explainModality, explainIG, explainSHAP } from "../services/api";

const MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"];
const CLASSES = ["BRCA", "HNSC", "LGG", "THCA"];

export default function ExplainableAI() {
  const [patients, setPatients] = useState([]);
  const [patientsLoading, setPatientsLoading] = useState(true);
  const [selectedId, setSelectedId] = useState("");
  const [selectedMods, setSelectedMods] = useState([...MODALITIES]);
  const [targetClass, setTargetClass] = useState("");
  const [modRes, setModRes] = useState(null);
  const [igRes, setIgRes] = useState(null);
  const [shapRes, setShapRes] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    getPatients()
      .then((pts) => {
        setPatients(pts);
        if (pts.length > 0) setSelectedId(pts[0].patient_id);
      })
      .catch(() => setError("Unable to load held-out test patients. Verify the backend server is running."))
      .finally(() => setPatientsLoading(false));
  }, []);

  const toggleMod = (m) =>
    setSelectedMods((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));

  const runXAI = async () => {
    setError("");
    if (!selectedId) {
      setError("Select a patient first.");
      return;
    }
    if (selectedMods.length === 0) {
      setError("Select at least one modality to compute attributions.");
      return;
    }
    setLoading(true);
    const tc = targetClass === "" ? null : Number(targetClass);
    try {
      const [m, ig, sh] = await Promise.all([
        explainModality(selectedId, selectedMods),
        explainIG(selectedId, selectedMods, tc, 10),
        explainSHAP(selectedId, selectedMods, tc, 10),
      ]);
      setModRes(m);
      setIgRes(ig);
      setShapRes(sh);
    } catch (e) {
      setError(e.response?.data?.detail || "Failed to compute XAI attributions.");
    } finally {
      setLoading(false);
    }
  };

  const modChart = modRes
    ? Object.entries(modRes.fusion_weights).map(([name, w]) => ({ name, weight: Number((w * 100).toFixed(2)) }))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#111111]">Explainable AI</h1>
        <p className="mt-1 text-sm text-[#5f6368]">
          Inspect modality-level fusion gating alongside Integrated Gradients and SHAP feature attributions.
        </p>
      </div>

      {error && (
        <div role="alert" className="flex items-center gap-2 p-3 bg-[#ffedea] border border-[#f5c2c0] text-[#831c1e] rounded-md text-sm">
          <AlertCircle className="w-4 h-4 shrink-0 text-[#c4242a]" />
          <span>{error}</span>
        </div>
      )}

      <div className="bg-white border border-[#e8e8e8] rounded-lg p-4 grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
        <div className="md:col-span-3">
          <label htmlFor="xai-patient" className="block text-xs font-medium text-[#5f6368] mb-1.5">
            Test patient
          </label>
          <select
            id="xai-patient"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            disabled={patientsLoading}
            className="w-full h-9 border border-[#d1d5db] bg-white rounded-md px-3 text-sm text-[#111111]"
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

        <div className="md:col-span-3">
          <label htmlFor="xai-target" className="block text-xs font-medium text-[#5f6368] mb-1.5">
            Target class
          </label>
          <select
            id="xai-target"
            value={targetClass}
            onChange={(e) => setTargetClass(e.target.value)}
            className="w-full h-9 border border-[#d1d5db] bg-white rounded-md px-3 text-sm text-[#111111]"
          >
            <option value="">Predicted class (auto)</option>
            {CLASSES.map((c, i) => (
              <option key={c} value={i}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div className="md:col-span-4">
          <span className="block text-xs font-medium text-[#5f6368] mb-1.5">Active modalities</span>
          <div className="flex flex-wrap gap-1.5">
            {MODALITIES.map((m) => {
              const active = selectedMods.includes(m);
              return (
                <button
                  key={m}
                  type="button"
                  aria-pressed={active}
                  onClick={() => toggleMod(m)}
                  className={`h-9 px-3 rounded-md text-xs font-medium border transition-colors ${
                    active
                      ? "bg-[#1d1f20] border-[#1d1f20] text-white"
                      : "bg-white border-[#d1d5db] text-[#5f6368] hover:text-[#111111]"
                  }`}
                >
                  {m}
                </button>
              );
            })}
          </div>
        </div>

        <div className="md:col-span-2">
          <button
            type="button"
            onClick={runXAI}
            disabled={loading || patientsLoading}
            className="w-full h-9 inline-flex items-center justify-center gap-1.5 px-4 bg-[#1d1f20] text-white rounded-md text-sm font-medium hover:bg-[#333638] disabled:opacity-50 transition-colors"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {loading ? "Computing..." : "Explain"}
          </button>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {[0, 1, 2].map((i) => (
            <div key={i} className="bg-white border border-[#e8e8e8] rounded-lg p-5 h-72 space-y-3">
              <div className="h-5 bg-[#f1f3f5] rounded w-1/2" />
              <div className="h-52 bg-[#f1f3f5] rounded" />
            </div>
          ))}
        </div>
      ) : !modRes ? (
        <div className="bg-white border border-dashed border-[#e5e7eb] rounded-lg p-10 text-center">
          <p className="text-sm font-medium text-[#111111]">No XAI explanation computed yet</p>
          <p className="text-xs text-[#5f6368] mt-1 max-w-md mx-auto">
            Select a patient, target cohort, and active modalities to compute ConfidenceGatedFusion weights, Integrated Gradients, and SHAP attributions.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="bg-white border border-[#e8e8e8] rounded-lg p-5">
            <h2 className="text-base font-medium text-[#111111]">Modality fusion weights</h2>
            <p className="text-xs text-[#5f6368] mt-1 mb-4">
              Predicted: <span className="font-semibold text-[#1d5fbf]">{modRes.predicted_class}</span> · Ground truth:{" "}
              <span className="font-medium text-[#111111]">{modRes.ground_truth}</span>
            </p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modChart} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e5e5" />
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(val) => [`${val}%`, "Fusion weight"]}
                    contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                  />
                  <Bar dataKey="weight" fill="#1d5fbf" radius={[2, 2, 0, 0]} maxBarSize={44} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {igRes && (
            <div className="bg-white border border-[#e8e8e8] rounded-lg p-5">
              <h2 className="text-base font-medium text-[#111111]">Integrated Gradients ({igRes.target_class})</h2>
              <p className="text-xs text-[#5f6368] mt-1 mb-4 tabular-nums">
                Convergence delta: {igRes.convergence_delta.toExponential(2)}
              </p>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={igRes.top_features} layout="vertical" margin={{ top: 4, right: 12, left: 16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e5e5" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                    <YAxis type="category" dataKey="feature" width={105} tick={{ fontSize: 11, fill: "#111111" }} axisLine={false} tickLine={false} />
                    <Tooltip
                      formatter={(val) => [Number(val).toFixed(4), "Attribution"]}
                      contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                    />
                    <ReferenceLine x={0} stroke="#9ca3af" />
                    <Bar dataKey="attribution" radius={[0, 2, 2, 0]}>
                      {igRes.top_features.map((f, i) => (
                        <Cell key={i} fill={f.attribution >= 0 ? "#247b50" : "#c4242a"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {shapRes && (
            <div className="bg-white border border-[#e8e8e8] rounded-lg p-5">
              <h2 className="text-base font-medium text-[#111111]">SHAP GradientExplainer ({shapRes.target_class})</h2>
              <p className="text-xs text-[#5f6368] mt-1 mb-4">Top 10 molecular features</p>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={shapRes.top_features} layout="vertical" margin={{ top: 4, right: 12, left: 16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e5e5" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                    <YAxis type="category" dataKey="feature" width={105} tick={{ fontSize: 11, fill: "#111111" }} axisLine={false} tickLine={false} />
                    <Tooltip
                      formatter={(val) => [Number(val).toFixed(4), "SHAP value"]}
                      contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                    />
                    <ReferenceLine x={0} stroke="#9ca3af" />
                    <Bar dataKey="attribution" radius={[0, 2, 2, 0]}>
                      {shapRes.top_features.map((f, i) => (
                        <Cell key={i} fill={f.attribution >= 0 ? "#1d5fbf" : "#c4242a"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
