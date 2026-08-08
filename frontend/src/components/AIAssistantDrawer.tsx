"use client";

import React, { useState, useRef, useEffect } from "react";
import { useAnalysis } from "@/context/AnalysisContext";
import { motion, AnimatePresence } from "framer-motion";
import { X, Send, Activity, User, HelpCircle, Bot } from "lucide-react";

export default function AIAssistantDrawer() {
  const { isDrawerOpen, setIsDrawerOpen, chatMessages, sendChatMessage } = useAnalysis();
  const [inputValue, setInputValue] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Suggestions that users can click to ask instantly
  const SUGGESTIONS = [
    "What is the Radial Nerve entrapment risk?",
    "Explain the Anterior Interosseous Artery threat",
    "Why is ORIF surgery recommended here?",
    "Compare the Radius and Ulna fractures",
  ];

  // Scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages, isDrawerOpen]);

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputValue.trim()) return;
    sendChatMessage(inputValue.trim());
    setInputValue("");
  };

  const handleSuggestionClick = (suggestion: string) => {
    sendChatMessage(suggestion);
  };

  return (
    <AnimatePresence>
      {isDrawerOpen && (
        <>
          {/* Backdrop overlay */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 0.5 }}
            exit={{ opacity: 0 }}
            onClick={() => setIsDrawerOpen(false)}
            className="fixed inset-0 z-40 bg-black/60 backdrop-blur-xs cursor-pointer"
          />

          {/* Slide-out Panel */}
          <motion.div
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", damping: 25, stiffness: 200 }}
            className="fixed right-0 top-0 bottom-0 w-full max-w-md z-50 glass-panel border-l border-glass-border flex flex-col shadow-2xl h-screen bg-dark-bg/95"
          >
            {/* Header */}
            <div className="p-4 border-b border-glass-border flex items-center justify-between bg-zinc-950/40">
              <div className="flex items-center gap-2">
                <div className="h-2.5 w-2.5 rounded-full bg-emerald-500 animate-pulse"></div>
                <div>
                  <h3 className="text-sm font-bold text-white tracking-wide">
                    Clinical AI Assistant
                  </h3>
                  <span className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest block">
                    Online // Llama-3-70b RAG
                  </span>
                </div>
              </div>
              <button
                onClick={() => setIsDrawerOpen(false)}
                className="p-1.5 rounded-lg border border-glass-border hover:border-zinc-700 hover:bg-zinc-900 transition-colors text-zinc-400 hover:text-white cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Chat History */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {chatMessages.map((msg) => {
                const isAI = msg.sender === "ai";
                return (
                  <div
                    key={msg.id}
                    className={`flex items-start gap-2.5 max-w-[85%] ${
                      isAI ? "self-start" : "self-end ml-auto flex-row-reverse"
                    }`}
                  >
                    {/* Avatar Icon */}
                    <div
                      className={`h-7 w-7 rounded-lg border flex items-center justify-center shrink-0 ${
                        isAI
                          ? "bg-cyber-cyan/10 border-cyber-cyan/30 text-cyber-cyan shadow-[0_0_10px_rgba(0,242,254,0.05)]"
                          : "bg-zinc-900 border-glass-border text-zinc-400"
                      }`}
                    >
                      {isAI ? <Bot className="h-4 w-4" /> : <User className="h-4 w-4" />}
                    </div>

                    {/* Chat Bubble */}
                    <div
                      className={`p-3 rounded-xl text-xs leading-relaxed ${
                        isAI
                          ? "bg-zinc-950/60 border border-glass-border text-zinc-300 rounded-tl-none"
                          : "bg-gradient-to-r from-cyber-cyan/15 to-cyber-purple/15 border border-cyber-cyan/20 text-white rounded-tr-none"
                      }`}
                    >
                      <p>{msg.text}</p>
                      <span className="block text-[8px] font-mono text-zinc-600 mt-1.5 text-right">
                        {msg.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                  </div>
                );
              })}
              <div ref={messagesEndRef} />
            </div>

            {/* Suggestion Prompts */}
            {chatMessages.length === 1 && (
              <div className="p-4 border-t border-glass-border/40 space-y-2">
                <span className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest block mb-1">
                  Suggested Enquiries
                </span>
                <div className="flex flex-col gap-1.5">
                  {SUGGESTIONS.map((s, idx) => (
                    <button
                      key={idx}
                      onClick={() => handleSuggestionClick(s)}
                      className="text-left w-full p-2 rounded-lg bg-zinc-950/40 border border-glass-border hover:border-cyber-cyan/40 text-[11px] text-zinc-400 hover:text-cyber-cyan font-medium transition-all duration-200 cursor-pointer flex items-center gap-1.5"
                    >
                      <HelpCircle className="h-3.5 w-3.5 shrink-0" />
                      <span>{s}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Text Input area */}
            <form onSubmit={handleSend} className="p-4 border-t border-glass-border bg-zinc-950/40">
              <div className="relative flex items-center">
                <input
                  type="text"
                  placeholder="Ask a clinical question about this case..."
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  className="w-full bg-zinc-950 border border-glass-border rounded-xl py-3 pl-4 pr-12 text-xs text-zinc-100 placeholder-zinc-600 focus:outline-none focus:border-cyber-cyan/50 focus:ring-1 focus:ring-cyber-cyan/20 transition-all"
                />
                <button
                  type="submit"
                  disabled={!inputValue.trim()}
                  className="absolute right-2 p-2 rounded-lg bg-gradient-to-r from-cyber-cyan to-cyber-purple disabled:opacity-40 disabled:pointer-events-none hover:shadow-[0_0_15px_rgba(0,242,254,0.3)] transition-all cursor-pointer text-dark-bg"
                >
                  <Send className="h-3.5 w-3.5" />
                </button>
              </div>
            </form>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
