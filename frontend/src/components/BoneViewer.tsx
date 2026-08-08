"use client";

import React, { Suspense, useState, useEffect } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, useGLTF, Center } from "@react-three/drei";
import * as THREE from "three";

function Model({ url, onError }: { url: string; onError?: () => void }) {
  const { scene } = useGLTF(url);

  useEffect(() => {
    scene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        // Keep backend colors intact if processed, apply fallback material only on templates
        if (!url.includes("processed")) {
          mesh.material = new THREE.MeshStandardMaterial({
            color: 0xE2E8F0,
            roughness: 0.4,
            metalness: 0.1,
            side: THREE.DoubleSide,
          });
        }
      }
    });
  }, [scene, url]);

  return <primitive object={scene} scale={2.0} />;
}

function Loader() {
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center bg-dark-bg/90 backdrop-blur-md z-10">
      <div className="h-10 w-10 rounded-full border-2 border-t-cyber-cyan border-b-cyber-purple animate-spin" />
      <span className="mt-4 text-[10px] font-mono text-zinc-500 tracking-widest">LOADING RECONSTRUCTION...</span>
    </div>
  );
}

function ErrorFallback({ message }: { message: string }) {
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center bg-dark-bg/80 backdrop-blur-md z-10">
      <div className="h-10 w-10 rounded-full border-2 border-amber-500/40 flex items-center justify-center text-amber-500 text-lg font-bold">!</div>
      <span className="mt-4 text-[10px] font-mono text-amber-500/80 tracking-widest text-center max-w-[200px]">{message}</span>
    </div>
  );
}

export default function BoneViewer() {
  const LOCAL_FALLBACK = "/forearm_Bones.glb";
  const [modelUrl, setModelUrl] = useState(LOCAL_FALLBACK);
  const [hasError, setHasError] = useState(false);

  useEffect(() => {
    const remotePath = window.localStorage.getItem("FV_BONES_PATH");
    if (remotePath) {
      const backendUrl = `http://127.0.0.1:8000${remotePath}?t=${Date.now()}`;
      // Validate the backend URL is reachable before switching
      fetch(backendUrl, { method: "HEAD" })
        .then((res) => {
          if (res.ok) {
            setModelUrl(backendUrl);
            setHasError(false);
          } else {
            console.warn("Backend bone model not available, using local fallback");
            setModelUrl(LOCAL_FALLBACK);
          }
        })
        .catch(() => {
          console.warn("Backend unreachable, using local bone model");
          setModelUrl(LOCAL_FALLBACK);
        });
    }
  }, []);

  if (hasError) {
    return (
      <div className="relative w-full h-full min-h-[300px]">
        <ErrorFallback message="MODEL LOAD ERROR — USING FALLBACK" />
      </div>
    );
  }

  return (
    <div className="relative w-full h-full min-h-[300px]">
      <Suspense fallback={<Loader />}>
        <Canvas camera={{ position: [0, 0, 4.5], fov: 45 }} gl={{ antialias: true }}>
          <ambientLight intensity={0.6} />
          <directionalLight position={[10, 10, 5]} intensity={1.2} />
          <pointLight position={[-10, -10, -5]} color="#4facfe" intensity={0.5} />
          <Center>
            <Model url={modelUrl} />
          </Center>
          <OrbitControls enablePan={true} makeDefault />
        </Canvas>
      </Suspense>
    </div>
  );
}