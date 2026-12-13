import { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, CartesianGrid } from "recharts";
import { Play, Upload, AlertCircle, X, FileSpreadsheet } from "lucide-react";
import { getPatients, predictPatient, predictUpload, explainPrediction, explainUpload } from "../services/api";
import PredictionExplanation from "../components/PredictionExplanation";

const MODALITIES = [
  { id: "CNV", dims: 500 },
  { id: "Methy", dims: 500 },
  { id: "miRNA", dims: 383 },
  { id: "mRNA", dims: 500 },
];

export default function PatientTesting() {
  const [mode, setMode] = useState("existing");
  const [patients, setPatients] = useState([]);
  const [patientsLoading, setPatientsLoading] = useState(true);
  const [selectedId, setSelectedId] = useState("");
  const [selectedMods, setSelectedMods] = useState(MODALITIES.map((m) => m.id));
  const [files, setFiles] = useState({});
  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [xaiLoading, setXaiLoading] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    getPatients()
      .then((data) => {
        setPatients(data);
        if (data.length > 0) setSelectedId(data[0].patient_id);
      })
      .catch(() => setError("Unable to load held-out test patients. Verify the backend server is running."))
      .finally(() => setPatientsLoading(false));
  }, []);

  const toggleMod = (m) => {
    setSelectedMods((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));
  };

  const handlePredictExisting = async () => {
    setError("");
    if (!selectedId) {
      setError("Select a held-out test patient before running inference.");
      return;
    }
    if (selectedMods.length === 0) {
      setError("Select at least one modality to run inference.");
      return;
    }
    setLoading(true);
    setExplanation(null);
    try {
      const res = await predictPatient(selectedId, selectedMods);
      setResult(res);
      setXaiLoading(true);
      explainPrediction(selectedId, selectedMods)
        .then(setExplanation)
        .catch(() => {})
        .finally(() => setXaiLoading(false));
    } catch (e) {
      setError(e.response?.data?.detail || "Prediction failed. Check backend connectivity.");
    } finally {
      setLoading(false);
    }
  };

  const handlePredictUpload = async () => {
    setError("");
    if (Object.keys(files).length === 0) {
      setError("Upload at least one modality CSV file.");
      return;
    }
    setLoading(true);
    setExplanation(null);
    try {
      const res = await predictUpload(files);
      setResult(res);
      setXaiLoading(true);
      explainUpload(files)
        .then(setExplanation)
        .catch(() => {})
        .finally(() => setXaiLoading(false));
    } catch (e) {
      setError(e.response?.data?.detail || "Upload prediction failed. Verify CSV dimensions match the model contract.");
    } finally {
      setLoading(false);
    }
  };

  const chartData = result
    ? Object.entries(result.probabilities).map(([name, prob]) => ({
        name,
        probability: Number((prob * 100).toFixed(2)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#111111]">Patient testing</h1>
          <p className="mt-1 text-sm text-[#5f6368]">
            Run live MAMF-Net classification under complete or artificially masked omics profiles.
          </p>
        </div>

        <div className="inline-flex rounded-md bg-[#eeeeee] p-1 self-start">
          <button
            type="button"
            aria-pressed={mode === "existing"}
            onClick={() => {
              setMode("existing");
              setResult(null);
              setExplanation(null);
              setError("");
            }}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors ${
              mode === "existing" ? "bg-white text-[#111111]" : "text-[#5f6368] hover:text-[#111111]"
            }`}
          >
            Held-out test patients
          </button>
          <button
            type="button"
            aria-pressed={mode === "upload"}
            onClick={() => {
              setMode("upload");
              setResult(null);
              setExplanation(null);
              setError("");
            }}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors ${
              mode === "upload" ? "bg-white text-[#111111]" : "text-[#5f6368] hover:text-[#111111]"
            }`}
          >
            Upload molecular CSVs
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="flex items-center gap-2 p-3 bg-[#ffedea] border border-[#f5c2c0] text-[#831c1e] rounded-md text-sm">
          <AlertCircle className="w-4 h-4 shrink-0 text-[#c4242a]" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        <div className="lg:col-span-5 bg-white border border-[#e8e8e8] rounded-lg p-5 space-y-5 flex flex-col justify-between">
          {mode === "existing" ? (
            <>
              <div className="space-y-5">
                <div>
                  <label htmlFor="patient-select" className="block text-xs font-medium text-[#5f6368] mb-1.5">
                    Held-out test patient
                  </label>
                  <select
                    id="patient-select"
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

                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-medium text-[#5f6368]">Available modalities</span>
                    <div className="flex gap-1.5">
                      <button
                        type="button"
                        onClick={() => setSelectedMods(MODALITIES.map((m) => m.id))}
                        className="text-xs px-2 py-0.5 rounded bg-[#f4f5f6] hover:bg-[#eeeeee] text-[#111111]"
                      >
                        All 4
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedMods(["CNV", "Methy"])}
                        className="text-xs px-2 py-0.5 rounded bg-[#f4f5f6] hover:bg-[#eeeeee] text-[#111111]"
                      >
                        CNV + Methy
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    {MODALITIES.map((m) => {
                      const active = selectedMods.includes(m.id);
                      return (
                        <button
                          key={m.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => toggleMod(m.id)}
                          className={`flex items-center justify-between px-3 py-2.5 rounded-md border text-left transition-colors ${
                            active
                              ? "border-[#1d1f20] bg-[#f9fafb] text-[#111111]"
                              : "border-[#e8e8e8] bg-white text-[#6b6b6b] hover:border-[#d1d5db]"
                          }`}
                        >
                          <div>
                            <div className="text-sm font-medium">{m.id}</div>
                            <div className="text-xs tabular-nums text-[#5f6368]">{m.dims} dims</div>
                          </div>
                          <span
                            className={`text-[11px] font-medium px-1.5 py-0.5 rounded tabular-nums ${
                              active ? "bg-[#1d1f20] text-white" : "bg-[#eeeeee] text-[#5f6368]"
                            }`}
                          >
                            {active ? "1" : "0"}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  <div className="mt-3 flex items-center justify-between text-xs text-[#5f6368] border-t border-[#f2f2f2] pt-2.5">
                    <span>Availability mask</span>
                    <span className="tabular-nums font-medium text-[#111111]">
                      [{MODALITIES.map((m) => (selectedMods.includes(m.id) ? 1 : 0)).join(", ")}]
                    </span>
                  </div>
                </div>
              </div>

              <button
                type="button"
                onClick={handlePredictExisting}
                disabled={loading || patientsLoading}
                className="w-full h-9 inline-flex items-center justify-center gap-2 px-4 bg-[#1d1f20] text-white rounded-md text-sm font-medium hover:bg-[#333638] disabled:opacity-50 transition-colors"
              >
                <Play className="w-3.5 h-3.5" />
                {loading ? "Running inference..." : "Run prediction"}
              </button>
            </>
          ) : (
            <>
              <div className="space-y-3">
                <p className="text-xs text-[#5f6368] leading-relaxed">
                  Upload 1 to 4 single-row preprocessed CSV files. Unuploaded modalities are masked out during fusion.
                </p>
                <div className="space-y-2">
                  {MODALITIES.map((m) => {
                    const file = files[m.id];
                    return (
                      <div
                        key={m.id}
                        className="flex items-center justify-between gap-3 border border-[#e8e8e8] rounded-md p-2.5 bg-[#f9fafb]"
                      >
                        <div className="min-w-0">
                          <div className="text-sm font-medium text-[#111111]">
                            {m.id} <span className="text-xs font-normal text-[#5f6368] tabular-nums">({m.dims} cols)</span>
                          </div>
                          {file ? (
                            <div className="text-xs text-[#1d5fbf] truncate flex items-center gap-1 mt-0.5">
                              <FileSpreadsheet className="w-3.5 h-3.5 shrink-0" />
                              <span className="truncate">{file.name}</span>
                            </div>
                          ) : (
                            <div className="text-xs text-[#6b6b6b] mt-0.5">Optional CSV</div>
                          )}
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          <label className="cursor-pointer px-2.5 py-1 bg-white border border-[#d1d5db] hover:bg-[#f4f5f6] rounded text-xs font-medium text-[#111111] transition-colors">
                            {file ? "Replace" : "Choose"}
                            <input
                              type="file"
                              accept=".csv"
                              className="sr-only"
                              onChange={(e) => {
                                const f = e.target.files?.[0];
                                if (f) setFiles((prev) => ({ ...prev, [m.id]: f }));
                              }}
                            />
                          </label>
                          {file && (
                            <button
                              type="button"
                              onClick={() =>
                                setFiles((prev) => {
                                  const next = { ...prev };
                                  delete next[m.id];
                                  return next;
                                })
                              }
                              aria-label={`Remove ${m.id} file`}
                              className="p-1 text-[#5f6368] hover:text-[#c4242a] rounded"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
              <button
                type="button"
                onClick={handlePredictUpload}
                disabled={loading}
                className="w-full h-9 inline-flex items-center justify-center gap-2 px-4 bg-[#1d1f20] text-white rounded-md text-sm font-medium hover:bg-[#333638] disabled:opacity-50 transition-colors"
              >
                <Upload className="w-3.5 h-3.5" />
                {loading ? "Running inference..." : "Upload & predict"}
              </button>
            </>
          )}
        </div>

        <div className="lg:col-span-7 bg-white border border-[#e8e8e8] rounded-lg p-5 min-h-[340px] flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-base font-medium text-[#111111]">Prediction output</h2>
              {result && (
                <span className="text-xs text-[#5f6368] tabular-nums">
                  Latency: {result.inference_time_ms} ms
                </span>
              )}
            </div>

            {loading ? (
              <div className="space-y-4">
                <div className="h-16 bg-[#f1f3f5] rounded" />
                <div className="h-44 bg-[#f1f3f5] rounded" />
              </div>
            ) : !result ? (
              <div className="flex flex-col items-center justify-center text-center py-16 px-4 border border-dashed border-[#e5e7eb] rounded-md">
                <p className="text-sm font-medium text-[#111111]">No inference run yet</p>
                <p className="text-xs text-[#5f6368] mt-1 max-w-sm">
                  Select a patient and modality mask, then run prediction to view cohort probabilities and fusion weights.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#f2f2f2]">
                  <div>
                    <div className="text-xs text-[#5f6368]">Predicted cohort</div>
                    <div className="text-2xl font-semibold text-[#1d5fbf] mt-0.5">{result.predicted_class}</div>
                  </div>

                  {result.ground_truth && (
                    <div className="text-right">
                      <div className="text-xs text-[#5f6368]">Ground truth</div>
                      <div className="mt-0.5 inline-flex items-center gap-2 text-lg font-medium text-[#111111]">
                        <span>{result.ground_truth}</span>
                        {result.predicted_class === result.ground_truth ? (
                          <span className="text-xs font-medium px-2 py-0.5 rounded bg-[#dcfae5] text-[#04250e]">
                            Match
                          </span>
                        ) : (
                          <span className="text-xs font-medium px-2 py-0.5 rounded bg-[#ffedea] text-[#831c1e]">
                            Mismatch
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </div>

                <div className="h-48">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e5e5" />
                      <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                      <Tooltip
                        formatter={(val) => [`${val}%`, "Probability"]}
                        contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                      />
                      <Bar dataKey="probability" radius={[2, 2, 0, 0]} maxBarSize={48}>
                        {chartData.map((entry, i) => (
                          <Cell
                            key={i}
                            fill={entry.name === result.predicted_class ? "#1d5fbf" : "#d1d5db"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>

          {result && (
            <div className="pt-3 border-t border-[#f2f2f2] flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[#5f6368]">ConfidenceGatedFusion weights</span>
              <div className="flex flex-wrap gap-3 tabular-nums text-[#111111]">
                {Object.entries(result.fusion_weights).map(([k, v]) => (
                  <span key={k}>
                    <span className="text-[#5f6368]">{k}</span> {(v * 100).toFixed(1)}%
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <PredictionExplanation explanation={explanation} loading={xaiLoading} />
    </div>
  );
}
