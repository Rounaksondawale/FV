"use client";

import React from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import { Activity, MessageSquareCode, LogOut, RefreshCw } from "lucide-react";

export default function Navbar() {
  const { user, logout, currentStep, resetPipeline, setIsDrawerOpen } = useAnalysis();

  if (!user) return null;

  return (
    <nav className="glass-panel sticky top-0 z-40 w-full border-b border-glass-border px-6 py-4 flex items-center justify-between">
      {/* Brand Logo */}
      <div className="flex items-center gap-3 cursor-pointer" onClick={resetPipeline}>
        <div className="relative flex items-center justify-center h-10 w-10 rounded-lg bg-gradient-to-tr from-cyber-cyan to-cyber-purple p-[1px]">
          <div className="flex h-full w-full items-center justify-center rounded-lg bg-dark-bg">
            <Activity className="h-5 w-5 text-cyber-cyan animate-pulse" />
          </div>
          {/* Outer glowing halo */}
          <div className="absolute inset-0 -z-10 rounded-lg bg-gradient-to-tr from-cyber-cyan to-cyber-purple opacity-40 blur-sm"></div>
        </div>
        <div>
          <span className="font-bold tracking-wider text-transparent bg-clip-text bg-gradient-to-r from-cyber-cyan to-cyber-purple text-lg">
            FRACTUREVISION
          </span>
          <span className="block text-[10px] text-zinc-500 tracking-widest font-mono">
            CLINICAL AI ENGINE v1.0
          </span>
        </div>
      </div>

      {/* Patient / Pipeline Status */}
      <div className="hidden md:flex items-center gap-8 text-sm font-mono text-zinc-400">
        <div>
          <span className="text-zinc-600 block text-[9px]">ACTIVE SUBJECT</span>
          <span className="text-zinc-200">Patient: #490-AX-RAD</span>
        </div>
        <div className="h-6 w-[1px] bg-glass-border"></div>
        <div>
          <span className="text-zinc-600 block text-[9px]">CURRENT STEP</span>
          <span className="text-cyber-cyan capitalize text-glow-cyan">
            {currentStep === "upload" && "Image Upload"}
            {currentStep === "landmark" && "Anatomical Landmark Marking"}
            {currentStep === "processing" && "Reconstruction Running"}
            {currentStep === "dashboard" && "Diagnostic Analysis"}
          </span>
        </div>
      </div>

      {/* Actions */}
      <div className="flex items-center gap-4">
        {currentStep === "dashboard" && (
          <button
            onClick={resetPipeline}
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg border border-glass-border hover:border-cyber-cyan/40 bg-zinc-950/40 text-xs font-medium text-zinc-300 hover:text-cyber-cyan transition-all duration-300"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>New Analysis</span>
          </button>
        )}

        <button
          onClick={() => setIsDrawerOpen(true)}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-gradient-to-r from-cyber-cyan/10 to-cyber-purple/10 border border-cyber-cyan/20 hover:border-cyber-cyan/60 text-xs font-semibold text-cyber-cyan hover:text-white transition-all duration-300 shadow-[0_0_15px_rgba(0,242,254,0.05)] cursor-pointer"
        >
          <MessageSquareCode className="h-4 w-4" />
          <span>Discuss with AI</span>
        </button>

        <div className="h-6 w-[1px] bg-glass-border"></div>

        {/* User profile / Logout */}
        <div className="flex items-center gap-3">
          <div className="hidden sm:block text-right">
            <span className="block text-xs font-medium text-zinc-300">Dr. Jones, MD</span>
            <span className="block text-[10px] text-zinc-500 font-mono">{user.email}</span>
          </div>
          <button
            onClick={logout}
            className="p-2 rounded-lg hover:bg-zinc-900 border border-transparent hover:border-glass-border text-zinc-400 hover:text-red-400 transition-all duration-300 cursor-pointer"
            title="Log Out"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </nav>
  );
}
