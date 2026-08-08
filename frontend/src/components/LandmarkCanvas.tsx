"use client";

import React, { useRef, useState, useEffect } from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import { 
  RotateCw, 
  Undo2, 
  Sparkles, 
  ChevronRight, 
  HelpCircle,
  RotateCcw
} from "lucide-react";

const LABELS = ["ulna head", "ulna tail", "radius head", "radius tail"] as const;
type LabelType = typeof LABELS[number];

export default function LandmarkCanvas() {
  const { xrayImage, landmarks, setLandmarks, clearLandmarks, runAnalysis } = useAnalysis();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  
  const [currentLabelIndex, setCurrentLabelIndex] = useState(0);
  const [rotation, setRotation] = useState<0 | 90 | 180 | 270>(0);
  const [imgElement, setImgElement] = useState<HTMLImageElement | null>(null);

  // Load image element
  useEffect(() => {
    if (!xrayImage) return;
    const img = new Image();
    img.src = xrayImage;
    img.onload = () => {
      setImgElement(img);
    };
  }, [xrayImage]);

  // Redraw canvas whenever landmarks, rotation or image elements change
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imgElement) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Set canvas dimensions based on image size and rotation
    const isRotated = rotation === 90 || rotation === 270;
    const drawWidth = isRotated ? imgElement.height : imgElement.width;
    const drawHeight = isRotated ? imgElement.width : imgElement.height;

    canvas.width = drawWidth;
    canvas.height = drawHeight;

    // Clear canvas
    ctx.clearRect(0, 0, drawWidth, drawHeight);

    // Apply rotation transformation
    ctx.save();
    ctx.translate(drawWidth / 2, drawHeight / 2);
    ctx.rotate((rotation * Math.PI) / 180);
    ctx.drawImage(
      imgElement,
      -imgElement.width / 2,
      -imgElement.height / 2,
      imgElement.width,
      imgElement.height
    );
    ctx.restore();

    // Draw existing landmark pins
    Object.entries(landmarks).forEach(([label, pos]) => {
      // Landmarks are saved in percentage coords (0-100) relative to canvas size
      const x = (pos.x / 100) * drawWidth;
      const y = (pos.y / 100) * drawHeight;

      // Select pin color
      let color = "#00F2FE"; // default cyan
      if (label === "ulna tail") color = "#0284C7";
      if (label === "radius head") color = "#F43F5E";
      if (label === "radius tail") color = "#F59E0B";

      // Draw pin outer glowing halo
      ctx.beginPath();
      ctx.arc(x, y, 16, 0, 2 * Math.PI);
      ctx.fillStyle = hexToRgba(color, 0.2);
      ctx.fill();

      ctx.beginPath();
      ctx.arc(x, y, 8, 0, 2 * Math.PI);
      ctx.fillStyle = hexToRgba(color, 0.4);
      ctx.fill();

      // Draw pin center solid dot
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();

      // Pin text tag background
      const text = label.toUpperCase();
      ctx.font = "bold 12px monospace";
      const textWidth = ctx.measureText(text).width;
      
      ctx.fillStyle = "rgba(10, 10, 10, 0.85)";
      ctx.fillRect(x + 12, y - 10, textWidth + 8, 20);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
      ctx.strokeRect(x + 12, y - 10, textWidth + 8, 20);

      // Pin text tag foreground
      ctx.fillStyle = "#F5F5F7";
      ctx.fillText(text, x + 16, y + 4);
    });

  }, [imgElement, landmarks, rotation]);

  const hexToRgba = (hex: string, alpha: number) => {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (currentLabelIndex >= LABELS.length) return; // All placed

    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    
    // Calculate click coordinates in percentage (0 to 100) relative to canvas width/height
    const clickX = ((e.clientX - rect.left) / rect.width) * 100;
    const clickY = ((e.clientY - rect.top) / rect.height) * 100;

    const currentLabel = LABELS[currentLabelIndex];
    
    setLandmarks((prev) => ({
      ...prev,
      [currentLabel]: { x: clickX, y: clickY },
    }));

    setCurrentLabelIndex((prev) => prev + 1);
  };

  const handleUndo = () => {
    if (currentLabelIndex === 0) return;
    
    const prevIndex = currentLabelIndex - 1;
    const prevLabel = LABELS[prevIndex];

    setLandmarks((prev) => {
      const copy = { ...prev };
      delete copy[prevLabel];
      return copy;
    });

    setCurrentLabelIndex(prevIndex);
  };

  const handleRotate = () => {
    setRotation((prev) => ((prev + 90) % 360) as any);
    // Rotating clears landmarks as they are bound to pixel boundaries
    clearLandmarks();
    setCurrentLabelIndex(0);
  };

  const startAnalysis = () => {
    runAnalysis();
  };

  const allPinsPlaced = currentLabelIndex === LABELS.length;

  return (
    <div className="w-full max-w-5xl mx-auto px-4 py-8 flex flex-col items-center">
      {/* Title */}
      <div className="text-center mb-6">
        <h1 className="text-xl md:text-2xl font-extrabold text-white tracking-tight">
          Anatomical Landmark Identification
        </h1>
        <p className="text-xs text-zinc-500 font-mono uppercase tracking-widest mt-1">
          Step 2 // Mark reference points for YOLO alignment
        </p>
      </div>

      {/* Guide Banner */}
      <div className="w-full max-w-3xl mb-6 bg-zinc-950/60 border border-glass-border rounded-xl p-4 flex items-start gap-3">
        <HelpCircle className="h-5 w-5 text-cyber-cyan shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="block text-xs font-semibold text-zinc-200">
            MARKING INSTRUCTIONS
          </span>
          <p className="text-xs text-zinc-400 leading-relaxed">
            Click on the canvas image to place reference pins. You must place them in this exact order: 
            <span className="text-cyber-cyan font-bold"> 1. Ulna Head</span> (top of ulna), 
            <span className="text-sky-500 font-bold"> 2. Ulna Tail</span> (bottom of ulna), 
            <span className="text-rose-400 font-bold"> 3. Radius Head</span> (top of radius), 
            <span className="text-amber-500 font-bold"> 4. Radius Tail</span> (bottom of radius).
          </p>
        </div>
      </div>

      {/* Marking Queue State */}
      <div className="w-full max-w-3xl mb-4 flex justify-between gap-2">
        {LABELS.map((label, idx) => {
          const isPlaced = idx < currentLabelIndex;
          const isActive = idx === currentLabelIndex;
          return (
            <div
              key={label}
              className={`flex-1 border p-2.5 rounded-lg flex items-center justify-between transition-all duration-300 ${
                isPlaced 
                  ? "bg-emerald-500/5 border-emerald-500/20 text-emerald-400" 
                  : isActive
                  ? "bg-cyber-cyan/5 border-cyber-cyan/30 text-cyber-cyan font-bold shadow-[0_0_10px_rgba(0,242,254,0.02)]"
                  : "bg-zinc-900/30 border-glass-border text-zinc-600"
              }`}
            >
              <div className="flex flex-col">
                <span className="text-[9px] font-mono block text-zinc-500">POINT 0{idx + 1}</span>
                <span className="text-xs capitalize">{label}</span>
              </div>
              <span className={`h-2.5 w-2.5 rounded-full ${
                isPlaced 
                  ? "bg-emerald-500" 
                  : isActive
                  ? "bg-cyber-cyan animate-pulse"
                  : "bg-zinc-800"
              }`}></span>
            </div>
          );
        })}
      </div>

      {/* Canvas Viewport Frame */}
      <div 
        ref={containerRef}
        className="glass-panel w-full max-w-3xl aspect-[16/9] min-h-[360px] rounded-2xl flex items-center justify-center relative overflow-hidden bg-zinc-950/40 p-4 border border-glass-border"
      >
        <canvas
          ref={canvasRef}
          onClick={handleCanvasClick}
          className="max-h-[380px] max-w-full object-contain cursor-crosshair border border-zinc-900 rounded-lg shadow-2xl"
        />

        {/* Scan line active effect */}
        <div className="scan-line"></div>
      </div>

      {/* Floating Action Toolbar */}
      <div className="mt-6 flex items-center gap-4 flex-wrap justify-center">
        {/* Rotate Button */}
        <button
          onClick={handleRotate}
          className="flex items-center gap-2 px-4 py-2.5 bg-zinc-900 border border-glass-border hover:border-zinc-700 text-xs font-semibold text-zinc-300 rounded-xl transition-all cursor-pointer"
        >
          <RotateCw className="h-4 w-4" />
          <span>Rotate 90°</span>
        </button>

        {/* Undo Button */}
        <button
          onClick={handleUndo}
          disabled={currentLabelIndex === 0}
          className="flex items-center gap-2 px-4 py-2.5 bg-zinc-900 border border-glass-border hover:border-zinc-700 text-xs font-semibold text-zinc-300 rounded-xl transition-all disabled:opacity-40 disabled:pointer-events-none cursor-pointer"
        >
          <Undo2 className="h-4 w-4" />
          <span>Undo Pin</span>
        </button>

        {/* Clear Button */}
        <button
          onClick={() => {
            clearLandmarks();
            setCurrentLabelIndex(0);
          }}
          disabled={currentLabelIndex === 0}
          className="flex items-center gap-2 px-4 py-2.5 bg-zinc-900 border border-glass-border hover:border-zinc-700 text-xs font-semibold text-zinc-300 rounded-xl transition-all disabled:opacity-40 disabled:pointer-events-none cursor-pointer"
        >
          <RotateCcw className="h-4 w-4" />
          <span>Clear All</span>
        </button>

        <div className="h-6 w-[1px] bg-glass-border"></div>

        {/* Run AI Analysis Button (Glowing Accent) */}
        <button
          onClick={startAnalysis}
          disabled={!allPinsPlaced}
          className={`flex items-center gap-2 px-6 py-3 rounded-xl text-xs font-bold transition-all shadow-[0_0_20px_rgba(0,242,254,0.1)] active:scale-95 duration-200 cursor-pointer ${
            allPinsPlaced
              ? "bg-gradient-to-r from-cyber-cyan to-cyber-purple text-dark-bg hover:shadow-[0_0_30px_rgba(0,242,254,0.35)]"
              : "bg-zinc-800 text-zinc-500 border border-glass-border opacity-50 cursor-not-allowed pointer-events-none shadow-none"
          }`}
        >
          <Sparkles className="h-4 w-4" />
          <span>RUN BONE AI ANALYSIS</span>
          <ChevronRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
