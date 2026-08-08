"use client";

import React, { useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";

function GeometricStructure() {
  const meshRef = useRef<THREE.Mesh>(null);
  const meshRefOuter = useRef<THREE.Mesh>(null);

  useFrame((state) => {
    const time = state.clock.getElapsedTime();
    if (meshRef.current) {
      meshRef.current.rotation.y = time * 0.05;
      meshRef.current.rotation.x = time * 0.03;
    }
    if (meshRefOuter.current) {
      meshRefOuter.current.rotation.y = time * -0.02;
      meshRefOuter.current.rotation.z = time * 0.01;
    }
  });

  return (
    <group position={[0, 0, -3]}>
      {/* Inner complex core */}
      <mesh ref={meshRef}>
        <icosahedronGeometry args={[4, 2]} />
        <meshBasicMaterial 
          color="#00f2fe" 
          wireframe 
          transparent 
          opacity={0.04} 
        />
      </mesh>
      
      {/* Outer simpler shell */}
      <mesh ref={meshRefOuter}>
        <icosahedronGeometry args={[7, 1]} />
        <meshBasicMaterial 
          color="#4facfe" 
          wireframe 
          transparent 
          opacity={0.02} 
        />
      </mesh>
    </group>
  );
}

export default function Background3D() {
  return (
    <div className="fixed inset-0 w-full h-full pointer-events-none" style={{ zIndex: -10 }}>
      {/* Deep medical dark gradient */}
      <div className="absolute inset-0 bg-gradient-to-br from-[#050505] via-[#0A0D14] to-[#020202] opacity-100 pointer-events-none" />
      
      <Canvas camera={{ position: [0, 0, 5], fov: 50 }} gl={{ antialias: true, alpha: true }}>
        <fog attach="fog" args={["#0A0D14", 2, 15]} />
        <GeometricStructure />
      </Canvas>
      
      {/* High-tech scanline overlay */}
      <div className="absolute inset-0 pointer-events-none mix-blend-overlay opacity-10 bg-[url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI0IiBoZWlnaHQ9IjQiPjxyZWN0IHdpZHRoPSI0IiBoZWlnaHQ9IjEiIGZpbGw9IiNmZmZmZmYiLz48L3N2Zz4=')]" />
    </div>
  );
}
