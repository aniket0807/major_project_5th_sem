import { useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, ReferenceLine, CartesianGrid } from "recharts";
import { ChevronDown, ChevronUp } from "lucide-react";

export default function PredictionExplanation({ explanation, loading }) {
  const [expanded, setExpanded] = useState(false);

  if (loading) {
    return (
      <div className="bg-white border border-[#e8e8e8] rounded-lg p-5 space-y-3">
        <div className="h-5 bg-[#f1f3f5] rounded w-1/3" />
        <div className="h-12 bg-[#f1f3f5] rounded" />
      </div>
    );
  }
  if (!explanation) return null;

  const modData = explanation.available_modalities.map((m) => ({
    name: m,
    weight: Number(((explanation.modality_contributions[m] || 0) * 100).toFixed(2)),
  }));

  return (
    <section className="bg-white border border-[#e8e8e8] rounded-lg p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-base font-medium text-[#111111]">Prediction explanation</h3>
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#eeeeee] hover:bg-[#e2e4e6] text-[#111111] rounded-md text-xs font-medium transition-colors"
        >
          {expanded ? "Hide detailed attribution charts" : "View detailed attribution charts"}
          {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      <p className="text-sm text-[#111111] bg-[#f9fafb] border border-[#e8e8e8] rounded-md p-3.5 leading-relaxed">
        {explanation.human_readable_explanation}
      </p>

      {explanation.missing_modalities?.length > 0 && (
        <p className="text-xs text-[#92400e] bg-[#fffbeb] border border-[#fde68a] rounded-md px-3 py-2">
          Masked modalities (excluded from fusion): {explanation.missing_modalities.join(", ")}
        </p>
      )}

      {expanded && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 pt-4 border-t border-[#f2f2f2]">
          <div>
            <h4 className="text-sm font-medium text-[#111111] mb-2">Available modality contributions</h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e5e5" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(val) => [`${val}%`, "Contribution"]}
                    contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                  />
                  <Bar dataKey="weight" fill="#1d5fbf" radius={[2, 2, 0, 0]} maxBarSize={44} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div>
            <h4 className="text-sm font-medium text-[#111111] mb-2">
              Integrated Gradients (Top 10, {explanation.target_class})
            </h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={explanation.integrated_gradients.top_features} layout="vertical" margin={{ top: 4, right: 12, left: 16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e5e5" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="feature" width={100} tick={{ fontSize: 11, fill: "#111111" }} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(val) => [Number(val).toFixed(4), "Attribution"]}
                    contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                  />
                  <ReferenceLine x={0} stroke="#9ca3af" />
                  <Bar dataKey="attribution" radius={[0, 2, 2, 0]}>
                    {explanation.integrated_gradients.top_features.map((f, i) => (
                      <Cell key={i} fill={f.attribution >= 0 ? "#247b50" : "#c4242a"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div>
            <h4 className="text-sm font-medium text-[#111111] mb-2">
              SHAP GradientExplainer (Top 10, {explanation.target_class})
            </h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={explanation.shap.top_features} layout="vertical" margin={{ top: 4, right: 12, left: 16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e5e5e5" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#5f6368" }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="feature" width={100} tick={{ fontSize: 11, fill: "#111111" }} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(val) => [Number(val).toFixed(4), "SHAP value"]}
                    contentStyle={{ borderRadius: "6px", borderColor: "#e8e8e8", fontSize: "12px" }}
                  />
                  <ReferenceLine x={0} stroke="#9ca3af" />
                  <Bar dataKey="attribution" radius={[0, 2, 2, 0]}>
                    {explanation.shap.top_features.map((f, i) => (
                      <Cell key={i} fill={f.attribution >= 0 ? "#1d5fbf" : "#c4242a"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
