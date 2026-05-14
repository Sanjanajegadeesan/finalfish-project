# agents/action_agent.py

class ActionAgent:
    def __init__(self):
        pass

    def recommendations(self, status, disease=None):
        if status == "Healthy":
            return {
                "feeding": "Feed small, high-quality portions 1–2 times/day. Avoid overfeeding.",
                "treatment": "No treatment required. Maintain good water quality (weekly 20% water changes).",
                "medical": "Maintain stable temperature and aeration; check ammonia, nitrite, and nitrate regularly."
            }

        d = (disease or "").lower()

        # ── Ich / White Spot ──────────────────────────────────────────────
        if "ich" in d or "white spot" in d:
            return {
                "feeding": "Reduce feeding slightly. Offer easily digestible food; avoid live food until recovered.",
                "treatment": (
                    "1. Isolate infected fish to a quarantine tank immediately.\n"
                    "2. Gradually raise temperature 1–2°C to speed up the parasite lifecycle (if safe for species).\n"
                    "3. Treat with Ich medication (Formalin-based or copper-based remedies).\n"
                    "4. Continue full treatment course as per product label.\n"
                    "5. Clean substrate daily and do partial water changes."
                ),
                "medical": "Use over-the-counter Ich medications. Salt baths (1 tbsp/5L) for tolerant species."
            }

        # ── Fin Rot / Tail Rot ────────────────────────────────────────────
        if "fin rot" in d or "tail rot" in d:
            return {
                "feeding": "Feed lightly with vitamin-enriched food to boost immunity.",
                "treatment": (
                    "1. Quarantine the fish.\n"
                    "2. Perform a 30% water change and improve filtration.\n"
                    "3. Add aquarium salt (1 tbsp per 10L) to reduce bacterial load.\n"
                    "4. Treat with antibacterial medication (API Fin & Body Cure or Melafix).\n"
                    "5. Continue treatment for 7–10 days."
                ),
                "medical": "Antibiotics: Kanamycin or Erythromycin. Consult a vet for severe cases."
            }

        # ── Bacterial Infection / Ulcers ──────────────────────────────────
        if "bacterial" in d or "ulcer" in d:
            return {
                "feeding": "Feed medicated food if available; offer light, easy-to-digest food.",
                "treatment": (
                    "1. Quarantine affected fish.\n"
                    "2. Add aquarium salt (1 tbsp per 5L) to reduce osmotic stress.\n"
                    "3. Keep water clean with frequent small water changes.\n"
                    "4. Treat with antibacterial solution (Melafix, API Furan-2, or similar).\n"
                    "5. For open wounds, apply topical antibiotic under vet guidance."
                ),
                "medical": "Kanamycin or Oxytetracycline in feed — consult vet before use."
            }

        # ── Columnaris / Cotton Mouth ─────────────────────────────────────
        if "columnaris" in d or "cotton" in d or "saddle" in d:
            return {
                "feeding": "Stop feeding for 2–3 days; resume with light, easy-to-digest food.",
                "treatment": (
                    "1. Quarantine immediately — Columnaris is highly contagious.\n"
                    "2. Lower temperature slightly (if species permits) — Columnaris thrives in warm water.\n"
                    "3. Treat with antibiotics (Kanamycin + Nitrofurazone combination works well).\n"
                    "4. Add aquarium salt (1 tbsp per 5L).\n"
                    "5. Change 30% of water daily during treatment."
                ),
                "medical": "Kanamycin + Nitrofurazone (Furanace) — most effective combination. Consult a vet."
            }

        # ── Velvet Disease ────────────────────────────────────────────────
        if "velvet" in d:
            return {
                "feeding": "Reduce feeding; offer high-quality food to support immunity.",
                "treatment": (
                    "1. Dim the tank lights — Velvet parasites are photosynthetic and light worsens them.\n"
                    "2. Quarantine all affected fish.\n"
                    "3. Treat with copper-based medication (Cupramine) following label dosing carefully.\n"
                    "4. Raise temperature slightly to speed up parasite lifecycle.\n"
                    "5. Treat for minimum 2 weeks."
                ),
                "medical": "Copper sulfate or Cupramine — DO NOT use with invertebrates or scaleless fish without vet advice."
            }

        # ── Dropsy ───────────────────────────────────────────────────────
        if "dropsy" in d or "pinecone" in d:
            return {
                "feeding": "Feed boiled, peeled peas (small amount) to relieve internal pressure; avoid protein-rich feeds.",
                "treatment": (
                    "1. Quarantine fish into a hospital tank.\n"
                    "2. Add Epsom salt (1 tsp per 4L) to relieve fluid retention.\n"
                    "3. Improve aeration and maintain clean, warm water (species-appropriate).\n"
                    "4. Treat with antibiotics — Dropsy is usually caused by internal bacterial infection.\n"
                    "5. Note: Dropsy is often fatal; early treatment gives best chance."
                ),
                "medical": "Kanamycin or Trimethoprim-Sulfa antibiotics. Consult an aquatic vet immediately."
            }

        # ── Swim Bladder ──────────────────────────────────────────────────
        if "swim bladder" in d or "floating" in d:
            return {
                "feeding": "Fast the fish for 3 days, then feed boiled, skinless peas. Avoid dry pellets.",
                "treatment": (
                    "1. Place fish in a shallow hospital tank so it can reach the surface easily.\n"
                    "2. Maintain warm, clean water (26–28°C).\n"
                    "3. Add aquarium salt (1 tsp per 5L).\n"
                    "4. If constipation-related: fasting + peas usually resolves within 1 week.\n"
                    "5. If bacterial: treat with antibiotics as advised by vet."
                ),
                "medical": "If persistent, consult a vet — may require manual drainage or antibiotic treatment."
            }

        # ── Fungal Infection ──────────────────────────────────────────────
        if "fungal" in d or "fungus" in d or "cotton-wool" in d or "cotton wool" in d:
            return {
                "feeding": "Feed lightly with vitamin-enriched food to support immune system.",
                "treatment": (
                    "1. Quarantine the fish.\n"
                    "2. Treat with antifungal medication (Pimafix or Methylene Blue).\n"
                    "3. Add aquarium salt (1 tbsp per 10L) to reduce fungal spread.\n"
                    "4. Improve water quality — fungi thrive in dirty water.\n"
                    "5. Continue treatment for 7–14 days."
                ),
                "medical": "Pimafix, Methylene Blue, or Malachite Green (follow dosing carefully). Vet consult for severe cases."
            }

        # ── Popeye / Exophthalmia ─────────────────────────────────────────
        if "popeye" in d or "exophthalmia" in d or "bulging eye" in d:
            return {
                "feeding": "Feed lightly; offer vitamin-enriched or medicated food.",
                "treatment": (
                    "1. Quarantine affected fish immediately.\n"
                    "2. Improve water quality with a 30% water change.\n"
                    "3. Add Epsom salt (1 tsp per 4L) to reduce eye swelling.\n"
                    "4. Treat with broad-spectrum antibiotics — Popeye is usually bacterial.\n"
                    "5. Treatment may take 2–4 weeks; be patient."
                ),
                "medical": "Kanamycin or Erythromycin are most effective. Consult a vet if only one eye is affected (may indicate injury)."
            }

        # ── Parasites / Anchor Worm ───────────────────────────────────────
        if "parasite" in d or "anchor worm" in d or "anchor" in d or "worm" in d:
            return {
                "feeding": "Maintain normal feeding with high-quality food to support immunity.",
                "treatment": (
                    "1. Quarantine affected fish.\n"
                    "2. Physically remove visible parasites with tweezers under magnification (anchor worms).\n"
                    "3. Treat wound with topical antiseptic (diluted Betadine).\n"
                    "4. Treat tank with anti-parasite medication (Dimilin or Potassium Permanganate bath).\n"
                    "5. Treat all fish in tank — parasites spread rapidly."
                ),
                "medical": "Diflubenzuron (Dimilin) is most effective for anchor worms. Consult a vet for dosing."
            }

        # ── Generic Unhealthy Fallback ────────────────────────────────────
        return {
            "feeding": "Feed lightly with easily digestible, high-quality food. Avoid overfeeding.",
            "treatment": (
                "1. Quarantine fish into a hospital tank.\n"
                "2. Perform a 30% water change and check all water parameters.\n"
                "3. Maintain optimal temperature and aeration.\n"
                "4. Observe for 48 hours and identify worsening symptoms.\n"
                "5. Apply broad-spectrum treatment if symptoms are clear."
            ),
            "medical": "Consult an aquatic veterinarian for accurate diagnosis and targeted treatment."
        }