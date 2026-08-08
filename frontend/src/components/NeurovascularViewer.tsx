"use client";

import React, { Suspense, useState, useEffect } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, useGLTF, Center } from "@react-three/drei";
import * as THREE from "three";

function Model({ url }: { url: string }) {
  const { scene } = useGLTF(url);

  useEffect(() => {
    scene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        const name = child.name.toLowerCase();
        
        // Check if the backend generated vertex colors for this mesh
        const hasVertexColors = mesh.geometry.hasAttribute('color');

        let baseColor = 0x6B7280;
        let emissiveColor = 0x000000;
        let emissiveIntensity = 0;

        // Base anatomical colors for emissive glow
        if (name.includes("artery") || (name.includes("art") && !name.includes("part") && !name.includes("cart"))) {
          baseColor = 0xEF4444;
          emissiveColor = 0xEF4444;
          emissiveIntensity = 0.2;
        } else if (name.includes("nerve") || name.includes("branch")) {
          baseColor = 0xF59E0B;
          emissiveColor = 0xF59E0B;
          emissiveIntensity = 0.2;
        } else if (name.includes("vein") || name.includes("vane") || name.includes("vien")) {
          baseColor = 0x3B82F6;
          emissiveColor = 0x3B82F6;
          emissiveIntensity = 0.2;
        }

        mesh.material = new THREE.MeshStandardMaterial({
          color: hasVertexColors ? 0xffffff : baseColor,
          vertexColors: hasVertexColors,
          roughness: 0.2,
          metalness: 0.6,
          emissive: new THREE.Color(emissiveColor),
          emissiveIntensity: emissiveIntensity,
          side: THREE.DoubleSide,
        });
      }
    });
  }, [scene, url]);

  return <primitive object={scene} scale={2.0} />;
}

function Loader() {
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center bg-dark-bg/90 backdrop-blur-md z-10">
      <div className="h-10 w-10 rounded-full border-2 border-t-cyber-purple border-b-cyber-cyan animate-spin" />
      <span className="mt-4 text-[10px] font-mono text-zinc-500 tracking-widest">MAP COMPILING...</span>
    </div>
  );
}

export default function NeurovascularViewer() {
  // Local fallback points to the file that actually exists in public/
  const LOCAL_FALLBACK = "/vanes_4.glb";
  const [modelUrl, setModelUrl] = useState(LOCAL_FALLBACK);

  useEffect(() => {
    const remotePath = window.localStorage.getItem("FV_SOFT_PATH");
    if (remotePath) {
      const backendUrl = `http://127.0.0.1:8000${remotePath}?t=${Date.now()}`;
      // Validate the backend URL is reachable before switching
      fetch(backendUrl, { method: "HEAD" })
        .then((res) => {
          if (res.ok) {
            setModelUrl(backendUrl);
          } else {
            console.warn("Backend soft tissue model not available, using local fallback");
            setModelUrl(LOCAL_FALLBACK);
          }
        })
        .catch(() => {
          console.warn("Backend unreachable, using local soft tissue model");
          setModelUrl(LOCAL_FALLBACK);
        });
    }
  }, []);

  return (
    <div className="relative w-full h-full min-h-[300px]">
      <Suspense fallback={<Loader />}>
        <Canvas camera={{ position: [0, 0, 4.5], fov: 45 }} gl={{ antialias: true }}>
          <ambientLight intensity={0.5} />
          <directionalLight position={[10, 10, 5]} intensity={1.0} />
          <pointLight position={[0, 0, 5]} color="#00f2fe" intensity={1.0} />
          <Center>
            <Model url={modelUrl} />
          </Center>
          <OrbitControls enablePan={true} makeDefault />
        </Canvas>
      </Suspense>
    </div>
  );
}