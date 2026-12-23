"""Adaptive references and diagnostic controls of the canonical comparison (Appendices D.3 and D.4; Tables D.1, D.2).

Every baseline is reduced to a retrieval decision per question. SeaKR, Rowen, Adaptive-RAG and SKR are protocol
adaptations and, like the information-need prompts, decide between the two fixed answer branches of the source
generator; Self-RAG is a full-system reference with its own generator, answers and decisions (Appendix D.3).
``benerag.baselines.registry`` maps each method name to its decision rule.

Modules:
  evaluation    decisions, served F1 and F1 / RR / U_call of a policy, paired gains against a reference policy
  generator     Qwen3.5-9B loading, chat rendering and decoding settings shared by the generation baselines
  seakr         SeaKR hidden-state uncertainty probe (three probes, simplified Gram score, fixed delta = -6)
  rowen         Rowen cross-lingual consistency trigger (fixed z_cl < 0.6 rule, common answer branches)
  adaptive_rag  two-branch Adaptive-RAG question classifier (T5-Large, Adaptive-RAG classifier recipe)
  skr           SKR question-only self-knowledge classifier (BERT-base)
  selfrag       Self-RAG full-system reference (own generator and reflection tokens)
  info_need     direct information-need prompting (verbalized probability and Yes/No, Appendix D.4)
  registry      method name -> decision rule
  canonical     every baseline evaluated from its stored outputs (Tables D.1 and D.2, Figure 3)
"""
