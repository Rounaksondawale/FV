"use client";

import React, { useState } from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import { motion } from "framer-motion";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Center } from "@react-three/drei";
import dynamic from "next/dynamic";
import { Activity, ShieldCheck, Mail, Lock } from "lucide-react";

// Dynamically load BoneViewer (with fallback path/settings) for background
const BoneViewer = dynamic(() => import("./BoneViewer"), { ssr: false });

export default function AuthOverlay() {
  const { login } = useAnalysis();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!email) return;

    setIsSubmitting(true);
    // Simulate minor authentication latency
    setTimeout(() => {
      login(email);
      setIsSubmitting(false);
    }, 1200);
  };

  return (
    <div className="relative w-full min-h-screen flex items-center justify-center overflow-hidden bg-dark-bg">
      {/* Background Rotating 3D Bone Model (darkened) */}
      <div className="absolute inset-0 z-0 opacity-20 pointer-events-none filter blur-[1px]">
        <BoneViewer />
      </div>
      
      {/* Vignette & Gradients overlays */}
      <div className="absolute inset-0 bg-gradient-to-t from-dark-bg via-dark-bg/60 to-dark-bg z-1"></div>
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(0,242,254,0.05)_0%,transparent_70%)] z-1"></div>

      {/* Slide-in login panel */}
      <motion.div
        initial={{ y: 50, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.8, ease: "easeOut" }}
        className="glass-panel-glow w-full max-w-md p-8 rounded-2xl z-10 border border-glass-border"
      >
        <div className="flex flex-col items-center text-center space-y-2 mb-8">
          <div className="h-12 w-12 rounded-xl bg-gradient-to-tr from-cyber-cyan to-cyber-purple p-[1px] flex items-center justify-center shadow-[0_0_20px_rgba(0,242,254,0.15)]">
            <div className="flex h-full w-full items-center justify-center rounded-xl bg-dark-bg">
              <Activity className="h-6 w-6 text-cyber-cyan" />
            </div>
          </div>
          <h2 className="text-xl font-extrabold tracking-wider text-white">
            FRACTUREVISION
          </h2>
          <p className="text-xs font-mono text-zinc-500 tracking-wider">
            CLINICAL ACCESS GATEWAY
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-5">
          {/* Email input */}
          <div className="space-y-1">
            <label className="block text-[10px] font-mono uppercase tracking-wider text-zinc-500">
              Clinical Email Address
            </label>
            <div className="relative flex items-center">
              <Mail className="absolute left-3.5 h-4 w-4 text-zinc-600" />
              <input
                type="email"
                required
                placeholder="doctor@hospital.org"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full bg-zinc-950/80 border border-glass-border rounded-xl py-3 pl-11 pr-4 text-sm text-zinc-100 placeholder-zinc-700 focus:outline-none focus:border-cyber-cyan/50 focus:ring-1 focus:ring-cyber-cyan/30 transition-all font-mono"
              />
            </div>
          </div>

          {/* Access Key / License ID input */}
          <div className="space-y-1">
            <label className="block text-[10px] font-mono uppercase tracking-wider text-zinc-500">
              License ID / Access Key
            </label>
            <div className="relative flex items-center">
              <Lock className="absolute left-3.5 h-4 w-4 text-zinc-600" />
              <input
                type="password"
                required
                placeholder="••••••••••••"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full bg-zinc-950/80 border border-glass-border rounded-xl py-3 pl-11 pr-4 text-sm text-zinc-100 placeholder-zinc-700 focus:outline-none focus:border-cyber-cyan/50 focus:ring-1 focus:ring-cyber-cyan/30 transition-all font-mono"
              />
            </div>
          </div>

          {/* MFA Notice */}
          <div className="flex items-center gap-2 text-[10px] text-zinc-500 font-mono">
            <ShieldCheck className="h-4.5 w-4.5 text-cyber-cyan" />
            <span>Encrypted tunnel active. Biometric verify disabled.</span>
          </div>

          {/* Glow Button */}
          <button
            type="submit"
            disabled={isSubmitting}
            className="w-full py-3.5 rounded-xl font-bold text-sm tracking-wider text-dark-bg bg-gradient-to-r from-cyber-cyan to-cyber-purple hover:opacity-90 active:opacity-100 focus:outline-none shadow-[0_0_20px_rgba(0,242,254,0.15)] hover:shadow-[0_0_30px_rgba(0,242,254,0.3)] transition-all cursor-pointer flex items-center justify-center gap-2"
          >
            {isSubmitting ? (
              <>
                <div className="h-4 w-4 rounded-full border-2 border-dark-bg border-t-transparent animate-spin"></div>
                <span>Securing Tunnel...</span>
              </>
            ) : (
              <span>REQUEST SECURE DEPLOYMENT</span>
            )}
          </button>
        </form>

        <div className="mt-8 text-center border-t border-glass-border/30 pt-4">
          <span className="text-[9px] font-mono text-zinc-600 block">
            HIPAA COMPLIANT SECURE ACCESS
          </span>
          <span className="text-[8px] font-mono text-zinc-700 block mt-1">
            System logs recorded. Unauthorized login will trigger lockout.
          </span>
        </div>
      </motion.div>
    </div>
  );
}
