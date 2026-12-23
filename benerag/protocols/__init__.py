"""Retrieval protocols: the routers under a changed retrieval branch (Appendices B.2, G.4 and H.3-H.8; Section 4.4).

The protocols produce Table 6 (retrieval sensitivity), Table 3, Table G.1 and Appendix H.3 (shared corpus), Tables 19
and 20 (context conditions, distractor ratio), Table 21 (distractor-free recovery) and Tables H.4 and H.5 (BGE pools).
Every protocol replaces only the retrieval (RAG) answer of each question; the no-retrieval branch, the router input
and therefore every frozen router score stay unchanged. The pipeline per protocol is
build contexts -> prepare RAG inputs -> generate RAG answers -> collect and score -> evaluate frozen, recalibrated
and retrained routers. ``registry.PROTOCOLS`` lists the protocols and the paper objects each one feeds.
"""
