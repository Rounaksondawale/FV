"use client";

import React from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import Navbar from "@/components/Navbar";
import AuthOverlay from "@/components/AuthOverlay";
import UploadZone from "@/components/UploadZone";
import LandmarkCanvas from "@/components/LandmarkCanvas";
import ProcessingTimeline from "@/components/ProcessingTimeline";
import DiagnosticDashboard from "@/components/DiagnosticDashboard";
import AIAssistantDrawer from "@/components/AIAssistantDrawer";

export default function Home() {
  const { currentStep } = useAnalysis();

  // 1. If user is not authenticated, lock screen on Auth overlay
  if (currentStep === "auth") {
    return <AuthOverlay />;
  }

  // 2. Render processing screen in a clean full-viewport modal
  if (currentStep === "processing") {
    return <ProcessingTimeline />;
  }

  return (
    <div className="min-h-screen flex flex-col bg-transparent text-foreground">
      {/* Foundational Navigation Shell */}
      <Navbar />

      {/* Main viewport */}
      <main className="flex-1 flex flex-col justify-center items-center">
        {currentStep === "upload" && <UploadZone />}
        {currentStep === "landmark" && <LandmarkCanvas />}
        {currentStep === "dashboard" && <DiagnosticDashboard />}
      </main>

      {/* Global Slide-out AI Copilot Drawer */}
      <AIAssistantDrawer />

      {/* Modern Dashboard Footnotes */}
      <footer className="w-full text-center py-6 border-t border-glass-border/30 text-[10px] font-mono text-zinc-600 bg-zinc-950/20">
        <span>© {new Date().getFullYear()} FRACTUREVISION MEDICAL SYSTEMS. ALL RIGHTS RESERVED. HIPAA / DICOM COMPLIANT.</span>
      </footer>
    </div>
  );
}
