"""BeneRAG: Benefit Supervision for Black-Box Selective Retrieval (method of Section 3, experiments of Section 4).

``labels``, ``text``, ``metrics``, ``policy`` and ``router`` implement the method (Section 3, Eqs. (1)-(7));
``stats`` holds the bootstrap and seed tests (Appendices A.3, F.2, G.4); ``analysis`` and ``figures`` produce the
evaluation tables and figures of Section 4 and Appendices A-I; ``data``, ``generation``, ``baselines``,
``protocols``, ``transfer`` and ``cost`` build the inputs, branch outputs, adaptive references, retrieval protocols,
transfer studies and cost accounting that these evaluations read.
"""
