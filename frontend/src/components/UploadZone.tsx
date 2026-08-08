"use client";

import React, { useState, useCallback } from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import { motion, AnimatePresence } from "framer-motion";
import { Upload, FileImage, ShieldAlert, Sparkles } from "lucide-react";

export default function UploadZone() {
  const { setXrayImage, setXrayFile, setCurrentStep } = useAnalysis();
  const [isDragActive, setIsDragActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setIsDragActive(true);
    } else if (e.type === "dragleave") {
      setIsDragActive(false);
    }
  }, []);

  const processFile = (file: File) => {
    if (!file.type.startsWith("image/")) {
      setErrorMsg("INVALID FILE TYPE. Please upload a valid 2D X-ray image (PNG/JPEG).");
      return;
    }
    setErrorMsg("");
    setXrayFile(file);

    const reader = new FileReader();
    reader.onload = (e) => {
      if (e.target?.result) {
        setXrayImage(e.target.result as string);
        setCurrentStep("landmark");
      }
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  }, []);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const loadDemo = () => {
    // Bypass and set a default demo image
    setXrayImage("/forearm_xray.png");
    setCurrentStep("landmark");
  };

  return (
    <div className="w-full max-w-3xl mx-auto px-4 py-12 md:py-20 flex flex-col items-center justify-center">
      {/* Step Banner */}
      <div className="text-center mb-8 space-y-2">
        <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight text-white">
          Upload Forensic Forearm Study
        </h1>
        <p className="text-sm text-zinc-400 max-w-md mx-auto">
          Please upload a high-contrast 2D forearm X-ray image containing the radius and ulna bones.
        </p>
      </div>

      {/* Drag & Drop Container */}
      <motion.div
        onDragEnter={handleDrag}
        onDragOver={handleDrag}
        onDragLeave={handleDrag}
        onDrop={handleDrop}
        whileHover={{ scale: 1.01 }}
        animate={{
          borderColor: isDragActive ? "rgba(0, 242, 254, 0.8)" : "rgba(255, 255, 255, 0.08)",
          boxShadow: isDragActive ? "0 0 30px rgba(0, 242, 254, 0.12)" : "0 0 0px transparent",
        }}
        transition={{ duration: 0.2 }}
        className={`w-full aspect-[16/9] min-h-[300px] border-2 border-dashed rounded-2xl flex flex-col items-center justify-center p-8 text-center cursor-pointer relative bg-zinc-950/40 backdrop-blur-md group`}
      >
        <input
          type="file"
          accept="image/*"
          onChange={handleChange}
          className="absolute inset-0 opacity-0 cursor-pointer z-10"
        />

        {/* Outer glows */}
        <div className="absolute inset-0 bg-gradient-to-tr from-cyber-cyan/5 to-cyber-purple/5 opacity-0 group-hover:opacity-100 transition-opacity duration-500 rounded-2xl -z-10"></div>

        <div className="space-y-4 max-w-sm flex flex-col items-center">
          <div className="relative flex items-center justify-center h-14 w-14 rounded-full bg-zinc-900 border border-glass-border shadow-[0_0_15px_rgba(255,255,255,0.02)] group-hover:border-cyber-cyan/50 group-hover:shadow-[0_0_20px_rgba(0,242,254,0.1)] transition-all">
            <Upload className="h-6 w-6 text-zinc-400 group-hover:text-cyber-cyan transition-colors" />
          </div>
          <div>
            <span className="block text-sm font-semibold text-zinc-200">
              Drag & drop diagnostic scan
            </span>
            <span className="block text-xs text-zinc-500 mt-1 font-mono">
              Supports PNG, JPEG, or DICOM exports up to 10MB
            </span>
          </div>
          <button className="px-4 py-2 bg-zinc-900 hover:bg-zinc-800 text-xs font-semibold text-zinc-300 rounded-lg border border-glass-border hover:border-zinc-700 transition-colors pointer-events-none">
            Browse Local Directory
          </button>
        </div>
      </motion.div>

      {/* Error Output */}
      <AnimatePresence>
        {errorMsg && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="w-full mt-6 bg-rose-500/10 border border-rose-500/20 text-rose-400 px-4 py-3 rounded-xl flex items-center gap-2 text-xs font-mono"
          >
            <ShieldAlert className="h-4.5 w-4.5 shrink-0" />
            <span>{errorMsg}</span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Bypass / Demo Study option */}
      <div className="mt-8 flex flex-col items-center space-y-3">
        <span className="text-xs text-zinc-600 font-mono">OR BYPASS FOR CLINICAL TEST</span>
        <button
          onClick={loadDemo}
          className="flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r from-cyber-cyan/15 to-cyber-purple/15 border border-cyber-cyan/30 hover:border-cyber-cyan/80 text-xs font-bold text-cyber-cyan hover:text-white rounded-xl shadow-[0_0_15px_rgba(0,242,254,0.05)] hover:shadow-[0_0_20px_rgba(0,242,254,0.15)] transition-all cursor-pointer"
        >
          <Sparkles className="h-4 w-4" />
          <span>LOAD DEMO FOREARM STUDY</span>
        </button>
      </div>
    </div>
  );
}
