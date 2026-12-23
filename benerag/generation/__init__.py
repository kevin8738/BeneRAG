"""Branch and target generation (Appendix A.1; Appendix F.2; Appendix H.1; Appendix H.9).

Modules:
  prompts     the no-retrieval, confidence and retrieval prompts shared by every generator (Appendix A.1)
  settings    decoding settings and the generator registry: the source generator, the transfer targets of Table 4
              (Qwen2.5-7B-Instruct among them, also the Appendix H.9 source generator)
  hf          local generation with chunk or process seeding and sharding
  api         GPT-4.1 and Claude Sonnet 4.5 requests (Appendix H.1)
  records     output records and the majority answer of the first K = 3 samples
  confidence  the first-token parser (Appendix A.1) and the unified parser (Appendix H.1)
  repeats     the repeated no-retrieval generations of Appendix F.2
  integrity   audit of the raw branch outputs
"""
