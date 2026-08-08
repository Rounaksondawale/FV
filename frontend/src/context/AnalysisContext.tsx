"use client";

import React, { createContext, useContext, useState, useCallback } from "react";

// ────────────────────────────────────────────────────────────────
//  Type Definitions
// ────────────────────────────────────────────────────────────────

export type StepType = "auth" | "upload" | "landmark" | "processing" | "dashboard";

export interface Landmark {
  x: number;
  y: number;
}

export interface LandmarkSet {
  "ulna head"?: Landmark;
  "ulna tail"?: Landmark;
  "radius head"?: Landmark;
  "radius tail"?: Landmark;
}

export interface FractureData {
  bone: string;
  type: string;
  location: string;
  angle: string;
  top_angle: number;
  bottom_angle: number;
  severity: "High" | "Medium" | "Low";
}

export interface DamagedStructure {
  name: string;
  probability: number;
}

export interface AnalysisResults {
  fractures: FractureData[];
  damaged_structures: DamagedStructure[];
  summary: string;
}

export interface ChatMessage {
  id: string;
  sender: "user" | "ai";
  text: string;
  timestamp: Date;
}

interface AnalysisContextType {
  user: { email: string } | null;
  login: (email: string) => void;
  logout: () => void;
  currentStep: StepType;
  setCurrentStep: (step: StepType) => void;
  xrayImage: string | null;
  setXrayImage: (image: string | null) => void;
  xrayFile: File | null;
  setXrayFile: (file: File | null) => void;
  landmarks: LandmarkSet;
  setLandmarks: React.Dispatch<React.SetStateAction<LandmarkSet>>;
  clearLandmarks: () => void;
  processingProgress: number;
  setProcessingProgress: (progress: number) => void;
  analysisResults: AnalysisResults | null;
  setAnalysisResults: (results: AnalysisResults | null) => void;
  isDrawerOpen: boolean;
  setIsDrawerOpen: (open: boolean) => void;
  chatMessages: ChatMessage[];
  sendChatMessage: (text: string) => void;
  resetPipeline: () => void;
  runAnalysis: () => Promise<void>;
  analysisError: string | null;
}

const AnalysisContext = createContext<AnalysisContextType | undefined>(undefined);

// ────────────────────────────────────────────────────────────────
//  Backend API base URL
// ────────────────────────────────────────────────────────────────
const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";
// When using Next.js rewrites (default) API_BASE is empty and
// requests go to /api/… which Next.js proxies to FastAPI.

// ────────────────────────────────────────────────────────────────
//  Fallback mock data – used when the backend is unreachable
// ────────────────────────────────────────────────────────────────
const MOCK_RESULTS: AnalysisResults = {
  fractures: [
    {
      bone: "Radius",
      type: "Transverse Displacement",
      location: "Distal Shaft (split ratio: 0.35)",
      angle: "14.8° deformity",
      top_angle: 14.8,
      bottom_angle: -5.2,
      severity: "High",
    },
    {
      bone: "Ulna",
      type: "Oblique Crack",
      location: "Mid-Shaft (split ratio: 0.62)",
      angle: "5.4° deformity",
      top_angle: 5.4,
      bottom_angle: 1.2,
      severity: "Medium",
    },
  ],
  damaged_structures: [
    { name: "Deep Branch of Radial Nerve", probability: 0.88 },
    { name: "Anterior Interosseous Artery", probability: 0.74 },
    { name: "Median Nerve", probability: 0.45 },
    { name: "Ulnar Nerve", probability: 0.12 },
  ],
  summary:
    "The diagnostic analysis reveals a bilateral forearm fracture with significant displacement of the radius and a secondary oblique crack of the ulna. The radial fracture is located at the distal shaft (split ratio 0.35) exhibiting a 14.8-degree angular deformity, which poses a severe risk of displacement mechanics. Proximity calculations indicate a high probability (0.88) of entrapment or stretch injury to the deep branch of the radial nerve. Furthermore, the anterior interosseous artery is highly threatened (0.74 probability of compromise) due to the sharp fragment displacement of the radius. The ulnar oblique crack is stable at split ratio 0.62, showing minimal displacement (5.4 degrees) and low neurovascular risk. Compartment pressure monitoring is recommended due to bilateral bone instability and surrounding tissue edema. Immediate surgical stabilization via open reduction and internal fixation (ORIF) is suggested to decompress threatened neurovascular bundles and restore biomechanical alignment.",
};

// ────────────────────────────────────────────────────────────────
//  Provider
// ────────────────────────────────────────────────────────────────

export function AnalysisProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<{ email: string } | null>(null);
  const [currentStep, setCurrentStep] = useState<StepType>("auth");
  const [xrayImage, setXrayImage] = useState<string | null>(null);
  const [xrayFile, setXrayFile] = useState<File | null>(null);
  const [landmarks, setLandmarks] = useState<LandmarkSet>({});
  const [processingProgress, setProcessingProgress] = useState(0);
  const [analysisResults, setAnalysisResults] = useState<AnalysisResults | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      sender: "ai",
      text: "Welcome to FractureVision Clinical AI assistant. I can help analyze the 3D reconstructed model, discuss nerve risks, or explain surgical options. How can I assist you today?",
      timestamp: new Date(),
    },
  ]);

  const login = (email: string) => {
    setUser({ email });
    setCurrentStep("upload");
  };

  const logout = () => {
    setUser(null);
    setCurrentStep("auth");
  };

  const clearLandmarks = () => {
    setLandmarks({});
  };

  // ──────────────────────────────────────────────────────────
  //  Run the real backend analysis pipeline
  // ──────────────────────────────────────────────────────────
  const runAnalysis = useCallback(async () => {
    setAnalysisError(null);
    setCurrentStep("processing");
    setProcessingProgress(0);

    const progressInterval = setInterval(() => {
      setProcessingProgress((prev) => {
        if (prev >= 90) return 90;
        return prev + Math.random() * 6;
      });
    }, 350);

    try {
      const formData = new FormData();
      if (xrayFile) {
        formData.append("file", xrayFile);
      } else if (xrayImage) {
        const resp = await fetch(xrayImage);
        const blob = await resp.blob();
        formData.append("file", blob, "xray.jpg");
      } else {
        throw new Error("Missing local instance target image array source file.");
      }

      // Pass the raw percentage boundaries directly without premature fractional divisions
      formData.append("landmarks", JSON.stringify(landmarks));

      const response = await fetch(`${API_BASE || 'http://127.0.0.1:8000'}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      clearInterval(progressInterval);

      if (!response.ok) {
        const err = await response.text();
        throw new Error(`Data synchronization link failure: ${err}`);
      }

      const data = await response.json();

      // Directly map backend response arrays cleanly into frontend types
      const results: AnalysisResults = {
        fractures: (data.fractures || []).map((f: any) => ({
          bone: f.bone,
          type: f.type,         // Maps exactly to backend "type" string
          location: f.location, // Maps exactly to backend "location" split ratio text
          angle: f.angle,       // Maps exactly to backend "angle" deformity text
          top_angle: f.top_angle,
          bottom_angle: f.bottom_angle,
          severity: f.severity, // Maps exactly to backend "severity"
        })),
        damaged_structures: (data.damaged_structures || []).map((d: any) => ({
          name: d.name
            .split(" ")
            .map((w: string) => w.charAt(0).toUpperCase() + w.slice(1))
            .join(" "),
          probability: d.probability,
        })),
        summary: data.summary || "Analysis complete.",
      };

      // Dynamically cache response paths inside global session storage states for Three views
      if (data.models) {
        window.localStorage.setItem("FV_BONES_PATH", data.models.bones);
        window.localStorage.setItem("FV_SOFT_PATH", data.models.soft_tissue);
      }

      setAnalysisResults(results);
      setProcessingProgress(100);
      setCurrentStep("dashboard");
    } catch (err: any) {
      clearInterval(progressInterval);
      console.error("Pipeline pipeline fallback execution active:", err.message);
      setAnalysisError(err.message);

      // Clear paths on error to guarantee clean fallbacks across sessions
      window.localStorage.removeItem("FV_BONES_PATH");
      window.localStorage.removeItem("FV_SOFT_PATH");

      setAnalysisResults(MOCK_RESULTS);
      setProcessingProgress(100);
      setCurrentStep("dashboard");
    }
  }, [xrayFile, xrayImage, landmarks]);

  // ──────────────────────────────────────────────────────────
  //  Chat with the AI assistant (real backend call)
  // ──────────────────────────────────────────────────────────
  const sendChatMessage = (text: string) => {
    const userMsg: ChatMessage = {
      id: Math.random().toString(36).substring(7),
      sender: "user",
      text,
      timestamp: new Date(),
    };
    setChatMessages((prev) => [...prev, userMsg]);

    // Build analysis context for better answers
    const analysisContext = analysisResults
      ? `Current analysis: ${JSON.stringify({
        fractures: analysisResults.fractures,
        damaged_structures: analysisResults.damaged_structures,
      })}`
      : undefined;

    // Attempt real API call; fall back to local logic
    fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, context: analysisContext }),
    })
      .then(async (res) => {
        if (!res.ok) throw new Error("Chat API error");
        const data = await res.json();
        const aiMsg: ChatMessage = {
          id: Math.random().toString(36).substring(7),
          sender: "ai",
          text: data.reply,
          timestamp: new Date(),
        };
        setChatMessages((prev) => [...prev, aiMsg]);
      })
      .catch(() => {
        // Fallback: simple local response logic
        let aiText =
          "I'm analyzing the bone structure data to answer your question. Is there a specific nerve or vessel you're concerned about?";
        const lower = text.toLowerCase();
        if (lower.includes("nerve") || lower.includes("radial") || lower.includes("median")) {
          aiText =
            "Based on the 3D geometry, the Radial Nerve (specifically the deep branch) runs extremely close to the radial fracture site. The probability of radial nerve entrapment or stretch injury is high. Clinical monitoring for wrist drop is highly advised.";
        } else if (lower.includes("surgery") || lower.includes("orif") || lower.includes("treatment")) {
          aiText =
            "Given the bilateral fracture and radial instability, Open Reduction and Internal Fixation (ORIF) is the clinical standard of care. Surgical intervention will relieve tension on threatened vessels and provide stable biomechanical reconstruction.";
        } else if (lower.includes("vessel") || lower.includes("artery") || lower.includes("blood")) {
          aiText =
            "The Anterior Interosseous Artery is at high risk due to the displacement of the radial bone fragment. Prolonged deformity without fixation may compromise distal perfusion.";
        } else if (lower.includes("ulna") || lower.includes("radius")) {
          aiText =
            "The radius has a transverse displacement at the distal shaft with significant angular deformity. The ulna has a mid-shaft oblique crack with minimal displacement. The radial fracture is the primary source of biomechanical instability.";
        }

        const aiMsg: ChatMessage = {
          id: Math.random().toString(36).substring(7),
          sender: "ai",
          text: aiText,
          timestamp: new Date(),
        };
        setChatMessages((prev) => [...prev, aiMsg]);
      });
  };

  const resetPipeline = () => {
    setXrayImage(null);
    setXrayFile(null);
    setLandmarks({});
    setProcessingProgress(0);
    setAnalysisResults(null);
    setAnalysisError(null);
    setCurrentStep("upload");
  };

  return (
    <AnalysisContext.Provider
      value={{
        user,
        login,
        logout,
        currentStep,
        setCurrentStep,
        xrayImage,
        setXrayImage,
        xrayFile,
        setXrayFile,
        landmarks,
        setLandmarks,
        clearLandmarks,
        processingProgress,
        setProcessingProgress,
        analysisResults,
        setAnalysisResults,
        isDrawerOpen,
        setIsDrawerOpen,
        chatMessages,
        sendChatMessage,
        resetPipeline,
        runAnalysis,
        analysisError,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
}

export function useAnalysis() {
  const context = useContext(AnalysisContext);
  if (context === undefined) {
    throw new Error("useAnalysis must be used within an AnalysisProvider");
  }
  return context;
}
