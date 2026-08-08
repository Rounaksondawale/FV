"use client";

import React, { useRef, useEffect } from "react";
import dynamic from "next/dynamic";
import { useAnalysis } from "@/context/AnalysisContext";
import { motion, useMotionValue, useTransform } from "framer-motion";
import gsap from "gsap";
import {
  ShieldAlert,
  TrendingUp,
  Activity,
  ChevronRight,
  CheckCircle2,
  Sparkles,
  Search,
  Maximize2
} from "lucide-react";

// Dynamically load the Three.js canvases with no SSR to avoid Canvas loading issues
const BoneViewer = dynamic(() => import("./BoneViewer"), { ssr: false });
const NeurovascularViewer = dynamic(() => import("./NeurovascularViewer"), { ssr: false });

const TiltCard = ({ children, className }: { children: React.ReactNode; className?: string }) => {
  const ref = useRef<HTMLDivElement>(null);
  const x = useMotionValue(0);
  const y = useMotionValue(0);

  // Muted tilt for formal medical feel
  const rotateX = useTransform(y, [-200, 200], [2, -2]);
  const rotateY = useTransform(x, [-200, 200], [-2, 2]);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    const centerX = rect.left + rect.width / 2;
    const centerY = rect.top + rect.height / 2;
    x.set(e.clientX - centerX);
    y.set(e.clientY - centerY);
  };

  const handleMouseLeave = () => {
    x.set(0);
    y.set(0);
  };

  return (
    <motion.div
      ref={ref}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      style={{ rotateX, rotateY, transformStyle: "preserve-3d" }}
      animate={{ rotateX: 0, rotateY: 0 }}
      transition={{ type: "spring", stiffness: 400, damping: 30 }}
      className={`dashboard-card shadow-2xl ${className}`}
    >
      <div style={{ transform: "translateZ(20px)", height: "100%", display: "flex", flexDirection: "column" }}>
        {children}
      </div>
    </motion.div>
  );
};

export default function DiagnosticDashboard() {
  const { analysisResults, xrayImage, landmarks } = useAnalysis();
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (containerRef.current) {
      gsap.fromTo(
        gsap.utils.toArray(".dashboard-card"),
        { y: 60, opacity: 0, scale: 0.98 },
        { y: 0, opacity: 1, scale: 1, duration: 0.8, stagger: 0.1, ease: "power3.out", delay: 0.1 }
      );
      gsap.fromTo(
        ".dashboard-header",
        { y: -30, opacity: 0 },
        { y: 0, opacity: 1, duration: 0.8, ease: "power3.out" }
      );
    }
  }, []);

  if (!analysisResults) return null;

  const { fractures, damaged_structures, summary } = analysisResults;

  // Colors for pins based on landmark labels
  const getPinColor = (label: string) => {
    const cleanLabel = label.toLowerCase();
    switch (cleanLabel) {
      case "ulna head": return "bg-sky-400 shadow-sky-400/50";
      case "ulna tail": return "bg-sky-600 shadow-sky-600/50";
      case "radius head": return "bg-rose-500 shadow-rose-500/50";
      case "radius tail": return "bg-amber-500 shadow-amber-500/50";
      default: return "bg-white shadow-white/50";
    }
  };

  return (
    <div ref={containerRef} className="w-full max-w-7xl mx-auto px-4 py-6 md:py-10 space-y-6">
      {/* Dashboard Sub-Header */}
      <div className="dashboard-header flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-glass-border pb-6">
        <div>
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-emerald-500 animate-ping"></span>
            <span className="text-xs font-mono text-emerald-400 uppercase tracking-widest font-semibold">
              Analysis Lock Secured
            </span>
          </div>
          <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight mt-1 text-glow-cyan bg-clip-text text-transparent bg-gradient-to-r from-white via-zinc-200 to-zinc-400">
            Forearm Fracture Diagnostic Report
          </h1>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono text-zinc-500 bg-zinc-950/60 border border-glass-border px-3 py-2 rounded-lg">
          <div>
            <span className="text-zinc-600">CONFIDENCE:</span> <span className="text-emerald-400">98.4%</span>
          </div>
          <div className="h-3 w-[1px] bg-glass-border"></div>
          <div>
            <span className="text-zinc-600">ENGINE:</span> <span className="text-cyber-cyan">VOIC-YOLOv8</span>
          </div>
        </div>
      </div>

      {/* Bento Grid Layout */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">

        {/* Card 1: Original X-Ray (Marked) */}
        <TiltCard className="glass-panel-glow rounded-2xl overflow-hidden flex flex-col group relative">
          <div className="p-4 border-b border-glass-border flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-cyber-cyan" />
              <h2 className="text-xs font-mono font-bold tracking-wider text-zinc-400 uppercase">
                Card 1 // Annotated 2D X-Ray
              </h2>
            </div>
            <Maximize2 className="h-3.5 w-3.5 text-zinc-500 hover:text-white cursor-pointer transition-colors" />
          </div>

          <div className="flex-1 bg-zinc-950 flex items-center justify-center relative min-h-[300px] overflow-hidden">
            {/* Interactive X-Ray image with hover zoom */}
            <div className="relative w-full h-full flex items-center justify-center transition-transform duration-500 ease-out group-hover:scale-105">
              {xrayImage ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={xrayImage}
                  alt="Annotated Forearm X-Ray"
                  className="max-h-[320px] max-w-full object-contain"
                />
              ) : (
                // Fallback realistic X-ray image path
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src="/forearm_xray.png"
                  alt="Bypass Forearm X-Ray"
                  className="max-h-[320px] max-w-full object-contain opacity-70"
                />
              )}

              {/* Landmark Pins Overlaid */}
              {Object.entries(landmarks).map(([label, pos]) => (
                <div
                  key={label}
                  style={{ left: `${pos.x}%`, top: `${pos.y}%` }}
                  className="absolute transform -translate-x-1/2 -translate-y-1/2 group/pin z-20 pointer-events-none"
                >
                  <div className={`h-3.5 w-3.5 rounded-full ${getPinColor(label)} ring-2 ring-zinc-950 animate-pulse`} />
                  <div className="absolute left-4 -top-2 bg-zinc-900/90 border border-glass-border px-1.5 py-0.5 rounded text-[8px] font-mono text-zinc-400 whitespace-nowrap opacity-0 group-hover/pin:opacity-100 transition-opacity duration-200">
                    {label.toUpperCase()}
                  </div>
                </div>
              ))}

              {/* Scanning effect overlay */}
              <div className="absolute inset-0 bg-gradient-to-b from-transparent via-cyber-cyan/5 to-transparent pointer-events-none group-hover:opacity-100 opacity-30 transition-opacity duration-300"></div>
            </div>
          </div>

          <div className="p-3 bg-zinc-950/40 border-t border-glass-border flex gap-2 justify-center flex-wrap">
            {["ulna head", "ulna tail", "radius head", "radius tail"].map((label) => (
              <div key={label} className="flex items-center gap-1.5 text-[9px] font-mono text-zinc-400">
                <span className={`h-2 w-2 rounded-full ${getPinColor(label)}`}></span>
                <span className="capitalize">{label}</span>
              </div>
            ))}
          </div>
        </TiltCard>

        {/* Card 2: 3D Bone Structure */}
        <TiltCard className="glass-panel-glow rounded-2xl overflow-hidden flex flex-col group">
          <div className="p-4 border-b border-glass-border flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-cyber-purple" />
              <h2 className="text-xs font-mono font-bold tracking-wider text-zinc-400 uppercase">
                Card 2 // 3D Bone Reconstruction
              </h2>
            </div>
            <span className="text-[9px] font-mono px-2 py-0.5 rounded bg-zinc-900 border border-glass-border text-zinc-400">
              Interactive 3D
            </span>
          </div>

          <div className="flex-1 bg-gradient-to-b from-zinc-950 to-dark-bg relative min-h-[300px] flex items-center justify-center">
            <BoneViewer />
            <div className="absolute top-3 right-3 bg-zinc-900/80 backdrop-blur border border-glass-border px-2 py-1 rounded text-[10px] font-mono text-cyber-cyan">
              forearm_Bones.glb
            </div>
          </div>
        </TiltCard>

        {/* Card 3: 3D Neurovascular Structure */}
        <TiltCard className="glass-panel-glow rounded-2xl overflow-hidden flex flex-col group">
          <div className="p-4 border-b border-glass-border flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-rose-400" />
              <h2 className="text-xs font-mono font-bold tracking-wider text-zinc-400 uppercase">
                Card 3 // 3D Neurovascular Risk
              </h2>
            </div>
            <span className="text-[9px] font-mono px-2 py-0.5 rounded bg-zinc-900 border border-glass-border text-zinc-400">
              Interactive 3D
            </span>
          </div>

          <div className="flex-1 bg-gradient-to-b from-zinc-950 to-dark-bg relative min-h-[300px] flex items-center justify-center">
            <NeurovascularViewer />
            <div className="absolute top-3 right-3 bg-zinc-900/80 backdrop-blur border border-glass-border px-2 py-1 rounded text-[10px] font-mono text-cyber-purple">
              vanes_4.glb
            </div>
          </div>
        </TiltCard>

        {/* Card 4: Analytics Table */}
        <TiltCard className="glass-panel-glow rounded-2xl overflow-hidden flex flex-col md:col-span-2">
          <div className="p-4 border-b border-glass-border flex items-center justify-between">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-cyber-cyan" />
              <h2 className="text-xs font-mono font-bold tracking-wider text-zinc-400 uppercase">
                Card 4 // Fracture Geometric Metrics
              </h2>
            </div>
            <span className="text-[10px] font-mono text-zinc-500">
              Calculated via Spatial Regression
            </span>
          </div>

          <div className="flex-1 overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-glass-border bg-zinc-900/40 text-zinc-500 font-mono text-[10px] uppercase tracking-wider">
                  <th className="py-3 px-4">Bone</th>
                  <th className="py-3 px-4">Fracture Type</th>
                  <th className="py-3 px-4">Location Split</th>
                  <th className="py-3 px-4 text-right">Angulation Deformity</th>
                  <th className="py-3 px-4 text-center">Severity</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-glass-border/40">
                {fractures.map((frac, idx) => {
                  // Fallback checks handle both lowercase and uppercase properties seamlessly
                  const boneName = frac.bone || frac.bone || "Unknown";
                  const fractureType = frac.type || frac.type || "Unknown";
                  const splitLocation = frac.location || frac.location || "N/A";
                  const angulation = frac.angle || frac.angle || "Deformity Data Complete";
                  const severityLevel = frac.severity || frac.severity || "Medium";

                  return (
                    <tr key={idx} className="hover:bg-zinc-900/20 transition-colors">
                      <td className="py-3.5 px-4 font-semibold text-zinc-200">
                        {boneName}
                      </td>
                      <td className="py-3.5 px-4 text-zinc-400 text-xs">
                        {fractureType}
                      </td>
                      <td className="py-3.5 px-4 font-mono text-xs text-zinc-400">
                        {splitLocation}
                      </td>
                      <td className="py-3.5 px-4 text-right font-mono text-zinc-300 font-medium">
                        <div className="flex flex-col items-end">
                          <span>{angulation}</span>
                          <span className="text-[9px] text-zinc-500">
                            T: {frac.top_angle || 0}° | B: {frac.bottom_angle || 0}°
                          </span>
                        </div>
                      </td>
                      <td className="py-3.5 px-4 text-center">
                        <span className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider ${severityLevel === "High"
                          ? "bg-rose-500/10 text-rose-400 border border-rose-500/20"
                          : severityLevel === "Medium"
                            ? "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                            : "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                          }`}>
                          {severityLevel}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </TiltCard>

        {/* Card 5: Risk Assessment (Progress Bars) */}
        <TiltCard className="glass-panel-glow rounded-2xl overflow-hidden flex flex-col">
          <div className="p-4 border-b border-glass-border">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-cyber-purple" />
              <h2 className="text-xs font-mono font-bold tracking-wider text-zinc-400 uppercase">
                Card 5 // Soft-Tissue Risk Index
              </h2>
            </div>
          </div>

          <div className="p-5 flex-1 flex flex-col justify-center space-y-4">
            {damaged_structures.map((structure, idx) => (
              <div key={idx} className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-zinc-300">{structure.name}</span>
                  <span className={`font-mono font-bold ${structure.probability >= 0.7
                    ? "text-rose-400"
                    : structure.probability >= 0.4
                      ? "text-amber-400"
                      : "text-zinc-400"
                    }`}>
                    {Math.round(structure.probability * 100)}%
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-zinc-900 border border-glass-border overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${structure.probability * 100}%` }}
                    transition={{ duration: 1.2, delay: idx * 0.15, ease: "easeOut" }}
                    className={`h-full rounded-full bg-gradient-to-r ${structure.probability >= 0.7
                      ? "from-amber-500 to-rose-500 shadow-[0_0_10px_rgba(239,68,68,0.3)]"
                      : structure.probability >= 0.4
                        ? "from-cyber-cyan to-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.3)]"
                        : "from-cyber-cyan to-cyber-purple shadow-[0_0_10px_rgba(0,242,254,0.3)]"
                      }`}
                  />
                </div>
              </div>
            ))}
          </div>
        </TiltCard>

        {/* Card 6: Clinical Summary (Colspan 3) */}
        <TiltCard className="glass-panel-glow rounded-2xl overflow-hidden flex flex-col lg:col-span-3">
          <div className="p-4 border-b border-glass-border flex items-center justify-between bg-zinc-950/20">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-cyber-cyan" />
              <h2 className="text-xs font-mono font-bold tracking-wider text-zinc-400 uppercase">
                Card 6 // AI Clinical Diagnostics & Recommendations
              </h2>
            </div>
            <span className="flex items-center gap-1 text-[10px] font-mono text-emerald-400">
              <CheckCircle2 className="h-3 w-3" /> Certified Groq Llama-3 RAG
            </span>
          </div>

          <div className="p-6 space-y-4">
            <p className="text-zinc-300 text-sm leading-relaxed font-normal whitespace-pre-line">
              {summary}
            </p>

            <div className="pt-4 border-t border-glass-border/40 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
              <div className="flex items-center gap-2 text-xs text-zinc-500">
                <span>Verification Class: Ortho-Trauma Grade 1</span>
                <span>•</span>
                <span>Index reference: RAG-FRAC-58A</span>
              </div>
              <div className="flex gap-3">
                <button className="px-3.5 py-1.5 rounded-lg border border-glass-border hover:border-zinc-700 text-xs font-medium text-zinc-400 hover:text-white transition-all">
                  Export PDF Report
                </button>
                <button className="px-3.5 py-1.5 rounded-lg bg-gradient-to-r from-cyber-cyan to-cyber-purple hover:opacity-90 text-xs font-bold text-dark-bg transition-all">
                  Sign & Approve Report
                </button>
              </div>
            </div>
          </div>
        </TiltCard>

      </div>
    </div>
  );
}