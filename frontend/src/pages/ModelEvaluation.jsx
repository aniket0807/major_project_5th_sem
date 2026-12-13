import { useEffect, useState } from "react";
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from "recharts";
import { AlertCircle } from "lucide-react";
import { getModelMetrics, getGlobalExplain } from "../services/api";

export default function ModelEvaluation() {
  const [metrics, setMetrics] = useState(null);
  const [globalXai, setGlobalXai] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.allSettled([getModelMetrics(), getGlobalExplain()])
      .then(([mRes, xRes]) => {
        if (mRes.status === "fulfilled") {
          setMetrics(mRes.value);
        } else {
          setError("Unable to load saved evaluation metrics. Verify the backend server is running.");
        }
        if (xRes.status === "fulfilled") {
          setGlobalXai(xRes.value.top_global_features || []);
        }
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-7 bg-[#f1f3f5] rounded w-64" />
        <div className="bg-white border border-[#e8e8e8] rounded-lg p-5 h-72" />
        <div className="bg-white border border-[#e8e8e8] rounded-lg p-5 h-64" />
      </div>
    );
  }

  if (error || !metrics) {
    return (
      <div role="alert" className="flex items-center gap-2 p-4 bg-[#ffedea] border border-[#f5c2c0] text-[#831c1e] rounded-lg text-sm">
        <AlertCircle className="w-4 h-4 shrink-0 text-[#c4242a]" />
        <span>{error || "No evaluation metrics available."}</span>
      </div>
    );
  }

  const randomMissing = metrics.missing_modality.filter(
    (r) => r.scenario.startsWith("Random") || r.scenario === "All 4 Modalities"
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#111111]">Held-out test evaluation</h1>
        <p className="mt-1 text-sm text-[#5f6368]">
          Benchmark performance across missingness rates, architectural ablations, and global ANOVA F-score biomarkers.
        </p>
      </div>

      <div className="bg-white border border-[#e8e8e8] rounded-lg p-5">
        <h2 className="text-base font-medium text-[#111111] mb-4">Missingness rate vs. performance</h2>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={randomMissing} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e5e5" />
              <XAxis dataKey="scenario" tick={{ fontSize: 12, fill: "#5f6368" }} axisLine={false} tickLine={false} />
              <YAxis domain={[0.5, 1.0]} tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
              <Tooltip
                formatter={(val) => Number(val).toFixed(4)}
                contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
              <Line
                type="linear"
                dataKey="accuracy"
                stroke="#1d5fbf"
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4 }}
                name="Accuracy"
              />
              <Line
                type="linear"
                dataKey="macro_f1"
                stroke="#6b6b6b"
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4 }}
                name="Macro-F1"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="bg-white border border-[#e8e8e8] rounded-lg p-5 overflow-x-auto">
        <h2 className="text-base font-medium text-[#111111] mb-4">Ablation study results</h2>
        <table className="w-full text-sm text-left border-collapse">
          <thead>
            <tr className="border-b border-[#e5e7eb] text-xs text-[#5f6368]">
              <th className="py-2 pr-4 font-normal">Variant</th>
              <th className="py-2 pr-4 font-normal">Scenario</th>
              <th className="py-2 pr-4 font-normal text-right">Accuracy</th>
              <th className="py-2 pr-4 font-normal text-right">Macro-F1</th>
              <th className="py-2 font-normal text-right">MCC</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#f2f2f2]">
            {metrics.ablation.map((r, i) => (
              <tr key={i} className="hover:bg-[#f9fafb] transition-colors">
                <td className="py-2.5 pr-4 font-medium text-[#111111]">{r.variant}</td>
                <td className="py-2.5 pr-4 text-[#5f6368]">{r.scenario}</td>
                <td className="py-2.5 pr-4 text-right tabular-nums text-[#111111]">
                  {Number(r.accuracy).toFixed(4)}
                </td>
                <td className="py-2.5 pr-4 text-right tabular-nums text-[#111111]">
                  {Number(r.macro_f1).toFixed(4)}
                </td>
                <td className="py-2.5 text-right tabular-nums text-[#111111]">
                  {Number(r.mcc).toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {globalXai.length > 0 && (
        <div className="bg-white border border-[#e8e8e8] rounded-lg p-5">
          <h2 className="text-base font-medium text-[#111111] mb-4">
            Global feature importance (top ANOVA F-score features)
          </h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalXai} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e5e5" />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={115}
                  tick={{ fontSize: 11, fill: "#111111" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(val) => [Number(val).toFixed(2), "ANOVA F-score"]}
                  contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                />
                <Bar dataKey="f_score" fill="#1d5fbf" radius={[0, 2, 2, 0]} maxBarSize={20} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
