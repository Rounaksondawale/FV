"use client";

import React, { useEffect, useRef } from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import { gsap } from "gsap";
import {
  Check,
  Activity,
  Loader2,
  Layers,
  Boxes,
  Compass,
  ActivitySquare,
} from "lucide-react";

interface Task {
  id: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  startPercentage: number;
}

const TASKS: Task[] = [
  { id: "seg", label: "Anatomical Segmentation", icon: Layers, startPercentage: 10 },
  { id: "recon", label: "Geometry Reconstruction", icon: Boxes, startPercentage: 35 },
  { id: "align", label: "Biomechanical Alignment", icon: Compass, startPercentage: 60 },
  { id: "neuro", label: "Neurovascular Assessment", icon: ActivitySquare, startPercentage: 85 },
];

function deriveTaskState(progress: number) {
  const completed: string[] = [];
  let active = "seg";

  TASKS.forEach((task, idx) => {
    if (progress >= task.startPercentage) {
      active = task.id;
    }
    const nextTask = TASKS[idx + 1];
    if (nextTask) {
      if (progress >= nextTask.startPercentage) {
        completed.push(task.id);
      }
    } else if (progress >= 98) {
      completed.push(task.id);
    }
  });

  return { completed, active };
}

export default function ProcessingTimeline() {
  const { processingProgress, analysisError } = useAnalysis();
  const progressVal = Math.floor(processingProgress);
  const { completed: completedTaskIds, active: activeTaskId } =
    deriveTaskState(progressVal);

  const percentageRef = useRef<HTMLSpanElement>(null);
  const progressBarRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!percentageRef.current) return;

    const tween = gsap.to(percentageRef.current, {
      scale: 1.05,
      duration: 0.5,
      repeat: -1,
      yoyo: true,
      ease: "power1.inOut",
    });

    return () => {
      tween.kill();
    };
  }, []);

  useEffect(() => {
    if (!progressBarRef.current) return;
    gsap.to(progressBarRef.current, {
      width: `${progressVal}%`,
      duration: 0.3,
      ease: "power2.out",
    });
  }, [progressVal]);

  const getTaskStyle = (task: Task) => {
    const isCompleted = completedTaskIds.includes(task.id);
    const isActive = activeTaskId === task.id && !isCompleted;

    if (isCompleted) {
      return "border-emerald-500/20 bg-emerald-500/5 text-emerald-400";
    }
    if (isActive) {
      return "border-cyber-cyan/30 bg-cyber-cyan/5 text-cyber-cyan shadow-[0_0_15px_rgba(0,242,254,0.05)]";
    }
    return "border-glass-border bg-zinc-900/10 text-zinc-500";
  };

  return (
    <div className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-dark-bg p-6 overflow-hidden">
      <div className="absolute inset-0 bg-[linear-gradient(to_right,rgba(255,255,255,0.02)_1px,transparent_1px),linear-gradient(to_bottom,rgba(255,255,255,0.02)_1px,transparent_1px)] bg-[size:40px_40px] pointer-events-none"></div>
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(0,242,254,0.03)_0%,transparent_60%)] pointer-events-none"></div>

      <div className="w-full max-w-xl flex flex-col items-center space-y-10 z-10">
        <div className="relative flex flex-col items-center justify-center">
          <div className="absolute h-40 w-40 rounded-full bg-gradient-to-tr from-cyber-cyan to-cyber-purple opacity-10 blur-xl animate-pulse"></div>

          <span className="text-[10px] font-mono text-zinc-500 tracking-widest uppercase mb-1">
            Reconstruction Progress
          </span>
          <div className="flex items-baseline">
            <span
              ref={percentageRef}
              className="text-7xl font-extrabold text-white tracking-tighter text-glow-cyan"
            >
              {progressVal}
            </span>
            <span className="text-2xl font-bold text-cyber-purple ml-1 font-mono">%</span>
          </div>
        </div>

        <div className="w-full h-2 bg-zinc-950 border border-glass-border rounded-full overflow-hidden relative">
          <div
            ref={progressBarRef}
            style={{ width: `${progressVal}%` }}
            className="h-full bg-gradient-to-r from-cyber-cyan to-cyber-purple rounded-full shadow-[0_0_10px_rgba(0,242,254,0.4)]"
          />
        </div>

        <div className="w-full space-y-3">
          {TASKS.map((task) => {
            const Icon = task.icon;
            const isCompleted = completedTaskIds.includes(task.id);
            const isActive = activeTaskId === task.id && !isCompleted;

            return (
              <div
                key={task.id}
                className={`w-full border p-4 rounded-xl flex items-center justify-between transition-all duration-500 ease-out ${getTaskStyle(task)}`}
              >
                <div className="flex items-center gap-3.5">
                  <div className="p-2 rounded-lg bg-zinc-950/60 border border-glass-border">
                    <Icon className="h-5 w-5 shrink-0" />
                  </div>
                  <span className="text-sm font-semibold tracking-wide">{task.label}</span>
                </div>

                <div className="flex items-center">
                  {isCompleted ? (
                    <div className="h-6 w-6 rounded-full bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
                      <Check className="h-3.5 w-3.5" />
                    </div>
                  ) : isActive ? (
                    <div className="flex items-center gap-2 text-xs font-mono font-bold text-cyber-cyan">
                      <Loader2 className="h-4.5 w-4.5 animate-spin" />
                      <span>ANALYZING...</span>
                    </div>
                  ) : (
                    <span className="text-[10px] font-mono text-zinc-700 tracking-wider">
                      WAITING
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        <div className="text-center">
          <span className="text-[10px] font-mono text-zinc-600 block uppercase tracking-widest">
            Processing YOLO Convolutional Layer Coordinates
          </span>
          <span className="text-[8px] font-mono text-zinc-700 block mt-1">
            Running depth-mapping RAG pipelines via Secure Medical Tunnel.
          </span>
          {analysisError && (
            <span className="text-[9px] font-mono text-amber-500/80 block mt-2 max-w-md mx-auto">
              Backend unavailable — showing demo results. ({analysisError})
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
