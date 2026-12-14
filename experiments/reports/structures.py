"""Draw schematic grouping rules with a common example, independent of model results."""

from html import escape

INK = "#17353d"
MID = "#47636d"
LINE = "#96aeb7"
GREEN = "#08735f"
BLUE = "#386ca0"
GOLD = "#96571a"
MINT = "#e0f5ed"
PALE = "#f1f5f6"
WHITE = "#ffffff"
QUESTION = "Was the carton torn?"
RESULT = "Package condition"


class Diagram:
    """A small SVG vocabulary for seeds, branches, centroids and labels."""

    def __init__(self, title, caption, height=320, header=QUESTION):
        self.title, self.caption, self.height = title, caption, height
        self.items = []
        self.rect(1, 1, 998, height - 2, WHITE, "#dbe6e8", 14)
        self.rect(22, 17, 6, 26, GREEN, GREEN, 3)
        self.text(42, 37, header, 22, INK, "start", True)
        self.text(972, 35, title.upper(), 15, MID, "end", True)
        self.path("M22 59 H978", "#dbe6e8", 1)

    def text(self, x, y, label, size=17, color=INK, anchor="middle", bold=False):
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                          f'font-weight="{700 if bold else 400}" fill="{color}">{escape(label)}</text>')

    def rect(self, x, y, w, h, fill, line, radius=8):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                          f'fill="{fill}" stroke="{line}"/>')

    def path(self, points, color=LINE, width=2, dashed=False):
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        self.items.append(f'<path d="{points}" stroke="{color}" stroke-width="{width}" '
                          f'fill="none" stroke-linejoin="round"{dash}/>')

    def arrow(self, x, y, end, color=LINE):
        self.path(f"M{x} {y} H{end - 4}", color)
        self.items.append(f'<path d="M{end - 8} {y - 5} l8 5 -8 5Z" fill="{color}"/>')

    def node(self, x, y, label, w, color=INK, fill=PALE, size=17):
        self.rect(x, y - 20, w, 40, fill, color if fill == MINT else "#d1dfe2")
        self.text(x + w / 2, y + 6, label, size, color, bold=True)

    def dot(self, x, y, color, r=6):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def diamond(self, x, y, color):
        self.items.append(f'<path d="M{x} {y - 9} l9 9 -9 9 -9 -9Z" fill="{color}"/>')

    def headers(self, *titles):
        for x, title in titles:
            self.text(x, 90, title, 16, MID, bold=True)

    def output(self):
        lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {self.height}" '
                 f'width="1000" height="{self.height}" role="img" font-family="Arial, Helvetica, sans-serif">',
                 f'<title>{escape(self.title)}</title><desc>{escape(self.caption)}</desc>',
                 *self.items, '</svg>', '']
        return "\n".join(lines), self.caption


def clustering():
    d = Diagram("Hybrid clustering",
                "Blend MiniLM and TF-IDF similarities for each pair, then subtract the blend from one. "
                "Complete linkage merges groups only while every distance across them stays below the cutoff.",
                345, "Which questions belong together?")
    d.headers((150, "All question pairs"), (445, "Blend similarities"), (800, "Merge by distance"))
    for y, letter, label in [(132, "A", QUESTION), (181, "B", "Was the box ripped?"),
                             (230, "C", "Was delivery late?"), (279, "D", "Did it arrive on time?")]:
        d.dot(36, y, GREEN if y < 200 else BLUE, 13)
        d.text(36, y + 5, letter, 15, WHITE, bold=True)
        d.text(60, y + 6, label, 17, INK, "start")
    d.path("M245 124 H258 V287 H245 M258 205 H285 V163 H315 M285 205 V247 H315")
    d.node(315, 163, "MiniLM cosine", 162, BLUE)
    d.node(315, 247, "TF-IDF cosine", 162, GOLD)
    d.path("M477 163 H505 V247 H477 M505 205 H535")
    d.dot(554, 205, GREEN, 23)
    d.text(554, 211, "Mix", 16, WHITE, bold=True)
    d.arrow(577, 205, 624, GREEN)
    for y, letter in zip((132, 181, 230, 279), "ABCD"):
        d.text(647, y + 6, letter, 18, bold=True)
    d.path("M666 132 H738 V181 H666 M738 156 H821", GREEN, 3)
    d.path("M666 230 H775 V279 H666 M775 254 H821", BLUE, 3)
    d.path("M821 156 H939 V254 H821", LINE, 2, True)
    d.path("M821 109 V295", INK, 2, True)
    d.text(821, 320, "Cutoff", 16, bold=True)
    d.text(341, 320, "Each question starts alone. Two groups remain at the cut.", 16, MID)
    return d.output()


def nearest():
    d = Diagram("Nearest seed",
                "Embed the new question and every labeled example. The single closest example supplies its intent.")
    d.headers((236, "Labeled examples in embedding space"), (699, "Copy the closest label"))
    centers = [(64, 134, "Deadline"), (85, 259, "Delivery time"), (407, 131, "Approval"),
               (410, 259, "Receipt"), (310, 193, "Packaging")]
    for x, y, _ in centers:
        d.path(f"M244 214 L{x} {y}", GREEN if x == 310 else LINE, 3 if x == 310 else 1.5, x != 310)
    for x, y, label in centers:
        d.dot(x, y, GREEN if x == 310 else BLUE, 8)
        if x == 310:
            d.text(x + 44, y + 24, label, 16, GREEN, bold=True)
        else:
            d.text(x, y - 15 if y < 250 else y + 30, label, 16, MID)
    d.diamond(244, 214, INK)
    d.text(249, 246, "New question", 16, INK, bold=True)
    d.arrow(350, 193, 512, GREEN)
    d.rect(516, 133, 450, 128, MINT, GREEN, 12)
    d.text(741, 162, "Nearest example", 16, GREEN, bold=True)
    d.text(741, 197, "“Was the outer packaging damaged when it arrived?”", 17)
    d.text(741, 236, RESULT, 20, GREEN, bold=True)
    return d.output()


def retrieval(rerank):
    title = "Global reranking" if rerank else "Hybrid retrieval"
    caption = ("Rank all seeds by the hybrid blend. TinyBERT reads the question with each of the three "
               "shortlisted seeds. The highest rescored pair supplies the label." if rerank else
               "For every seed, blend semantic similarity with keyword overlap. Copy the label of the best match across all intents.")
    d = Diagram(title, caption)
    d.headers((122, "Each question–seed pair"), (355, "Two comparisons"),
              (564, "All seeds"), (834, "Rerank the top three" if rerank else "Choose a label"))
    d.node(27, 155, "Question", 180)
    d.node(27, 239, "Labeled seed", 180)
    d.path("M207 155 H230 V239 H207 M230 197 H252 V155 H272 M252 197 V239 H272")
    d.node(272, 155, "MiniLM cosine", 168, BLUE)
    d.node(272, 239, "TF-IDF cosine", 168, GOLD)
    d.path("M440 155 H465 V239 H440")
    d.arrow(465, 197, 491, GREEN)
    d.node(491, 197, "Blend + rank", 145, GREEN, MINT)
    if rerank:
        d.arrow(636, 197, 677, GREEN)
        d.rect(678, 119, 141, 156, PALE, "#d1dfe2")
        for y, label in zip((148, 197, 246), ("Pair A", "Pair B", "Pair C")):
            d.text(693, y + 5, label, 16, MID, "start")
            d.arrow(751, y, 775, BLUE)
            d.dot(793, y, GREEN if y == 197 else BLUE)
        d.text(748, 300, "TinyBERT", 16, BLUE, bold=True)
        d.arrow(819, 197, 845, GREEN)
        d.text(909, 167, "Best pair", 16, MID)
        d.rect(845, 178, 132, 66, MINT, GREEN)
        d.text(911, 204, "Package", 17, GREEN, bold=True)
        d.text(911, 226, "condition", 17, GREEN, bold=True)
    else:
        d.path("M636 197 H659 V135 H682", GREEN)
        for i in range(5):
            d.dot(694, 135 + i * 31, GREEN if i == 0 else LINE, 7)
        d.arrow(707, 135, 764, GREEN)
        d.node(764, 135, RESULT, 212, GREEN, MINT)
        d.text(869, 198, "Highest blended", 17, MID)
        d.text(869, 221, "similarity wins", 17, MID)
    return d.output()


def bank(d, x, y, mode, selected):
    """Draw a set of five seeds and how they contribute to one intent."""
    color = GREEN if selected else BLUE
    top = mode in ("top", "hybrid top", "rerank")
    for i in range(5):
        active = not top or i in (1, 3)
        xx = x + i * 22
        if active:
            d.path(f"M{xx} {y - 7} V{y + 8} H{x + 113}", color, 1.5)
        d.dot(xx, y - 7, color if active else "#cad7dd", 6)
    if top:
        d.path(f"M{x + 113} {y + 8} v-13 h11 M{x + 113} {y + 8} h11", color, 1.5)
        for offset in (-5, 8):
            d.dot(x + 130, y + offset, color, 5)
    elif mode == "hybrid center":
        d.path(f"M{x + 112} {y + 8} V{y - 10} H{x + 128}", color, 1.5)
        d.diamond(x + 133, y - 10, BLUE)
        d.diamond(x + 133, y + 9, GOLD)
    else:
        d.diamond(x + 121, y + 8, color)


def flat(title, mode, caption):
    rules = {
        "center": ("All seeds → center", "Cosine to center"),
        "hybrid center": ("Two centers", "Blend two cosines"),
        "top": ("Closest two seeds", "Mean cosine"),
        "hybrid top": ("Best two by blend", "Mean blend"),
        "rerank": ("Best two by blend", "TinyBERT → mean"),
    }
    pick, aggregate = rules[mode]
    d = Diagram(title, caption)
    d.headers((119, "Compare every intent"), (341, pick), (581, "One score per intent"), (872, "Highest wins"))
    for i, label in enumerate(("Arrival deadline", RESULT, "Refund approval")):
        y, selected = 134 + 66 * i, i == 1
        color = GREEN if selected else MID
        d.node(20, y, label, 203, color, MINT if selected else PALE)
        d.arrow(223, y, 254)
        bank(d, 268, y, mode, selected)
        d.arrow(430, y, 473)
        d.node(473, y, aggregate, 213, color, MINT if selected else PALE)
        d.path(f"M686 {y} H723 V200", GREEN if selected else LINE)
    d.arrow(723, 200, 766, GREEN)
    d.node(766, 200, RESULT, 212, GREEN, MINT)
    if mode == "hybrid center":
        d.diamond(235, 304, BLUE)
        d.text(252, 310, "MiniLM center", 16, MID, "start")
        d.diamond(477, 304, GOLD)
        d.text(494, 310, "TF-IDF center", 16, MID, "start")
    return d.output()


def routed(title, mode, hybrid, caption):
    d = Diagram(title, caption, 346)
    d.headers((114, "Pick a topic"), (330, "Keep one branch"), (580, "Eligible intents"), (853, "Choose the intent"))
    d.node(20, 201, "Topic centers", 185)
    d.text(112, 249, "Blend two cosines" if hybrid else "MiniLM cosine", 16, BLUE)
    d.path("M205 201 H227 V159 H252", GREEN, 3)
    d.path("M227 201 V289 H252", LINE, 2, True)
    d.node(252, 159, "Delivery", 143, GREEN, MINT)
    d.node(252, 289, "Refund", 143, MID)
    d.path("M395 289 H434", LINE, 2, True)
    d.text(445, 295, "Refund intents excluded", 16, MID, "start")
    d.path("M395 159 H420 V125 M420 159 V235", GREEN, 2)
    for i, label in enumerate(("Arrival deadline", RESULT, "Delivery time")):
        y = 125 + 55 * i
        d.arrow(420, y, 452, GREEN)
        d.node(452, y, label, 224, GREEN if i == 1 else MID, MINT if i == 1 else PALE)
        d.path(f"M676 {y} H704 V180")
    d.arrow(704, 180, 733, GREEN)
    rule, detail = {
        "center": ("Compare centers", "MiniLM cosine"),
        "hybrid center": ("Compare centers", "Blend two cosines"),
        "top": ("Two per intent", "Mean cosine"),
        "hybrid top": ("Two per intent", "Mean hybrid score"),
        "qwen": ("Qwen", "Definitions + examples"),
    }[mode]
    d.rect(734, 137, 241, 86, PALE, "#cfdee0")
    d.text(854, 173, rule, 18, bold=True)
    d.text(854, 201, detail, 17, BLUE)
    d.path("M854 223 V265", GREEN)
    d.items.append(f'<path d="M848 258 l6 10 6 -10Z" fill="{GREEN}"/>')
    d.node(734, 289, RESULT, 241, GREEN, MINT, 18)
    return d.output()


def diagrams():
    """Return the structural diagrams in the order used in the README."""
    charts = {
        "Hybrid clustering": clustering(),
        "Nearest seed": nearest(),
        "Hybrid retrieval": retrieval(False),
        "Global reranking": retrieval(True),
    }
    for title, mode, caption in [
        ("Per-intent reranking", "rerank",
         "Keep the two best hybrid matches from each intent. TinyBERT rescores each question–seed pair. "
         "Compare the average of the two new scores for each intent."),
        ("Flat centroid", "center",
         "Each dot is a seed. Average the normalized seed vectors in each intent to get its center, shown as a diamond. "
         "Pick the center with the highest cosine similarity to the question."),
        ("Hybrid centroid", "hybrid center",
         "Build two centers per intent, one from embeddings and one from TF-IDF vectors. "
         "Blend the question’s similarities to those centers, then choose the best intent."),
        ("Top two", "top",
         "Compare the question with every seed. In each intent, average only the two highest cosine similarities."),
        ("Hybrid top two", "hybrid top",
         "Blend semantic and keyword similarities for each seed first. Average the two highest blends in each intent."),
    ]:
        charts[title] = flat(title, mode, caption)
    for title, mode, hybrid, caption in [
        ("Routed centroid", "center", False,
         "Use MiniLM to find the closest topic center. Compare only the intent centers inside that topic."),
        ("Routed hybrid centroid", "hybrid center", True,
         "Blend semantic and keyword similarities between the question and each topic’s centers. "
         "Repeat the blend for the intent centers in the chosen topic."),
        ("Hybrid routing only", "center", True,
         "Use keywords alongside MiniLM to choose the topic. Within that topic, compare only MiniLM intent centers."),
        ("Routed top two", "top", False,
         "Choose a topic by its MiniLM center. Within it, average the two closest seed similarities per intent."),
        ("Routed hybrid top two", "hybrid top", True,
         "Choose a topic with a blend of semantic and keyword similarities. Within it, average the two best blended seed scores per intent."),
        ("Routed Qwen", "qwen", False,
         "Select a topic using MiniLM. Give Qwen the question, definitions and examples for the remaining intents. "
         "Pick the label whose answer letter Qwen favors."),
    ]:
        charts[title] = routed(title, mode, hybrid, caption)
    return charts


def linkage_diagram():
    """Contrast two linkage rules on a schematic pair of candidate merges."""
    d = Diagram("Average linkage", "Complete linkage uses the largest cross-group distance. "
                "Average linkage uses all cross-group distances equally.",
                304, "Which question joins the pair next?")
    d.headers((169, "Candidate distances"), (512, "Complete linkage"), (837, "Average linkage"))
    for x, y, label in [(55, 133, "A"), (55, 251, "B"), (276, 133, "C"), (276, 251, "D")]:
        color = BLUE if x == 55 else GREEN
        d.dot(x, y, color, 16)
        d.text(x, y + 6, label, 16, WHITE, bold=True)
    d.path("M55 150 V234", BLUE, 4)
    d.path("M72 133 H259 M72 251 H259 M70 141 L261 243 M70 243 L261 141", MID)
    for x, y, label in [(165, 124, "0.20"), (165, 275, "0.34"),
                        (101, 224, "0.40"), (101, 160, "0.34")]:
        d.rect(x - 22, y - 16, 44, 21, WHITE, WHITE)
        d.text(x, y, label, 15)
    for x, picked in [(390, "D"), (712, "C")]:
        rule = "max" if picked == "D" else "mean"
        c = "0.40" if picked == "D" else "0.30"
        d.text(x + 123, 141, f"C    {rule}(0.20, 0.40) = {c}", 17, INK)
        d.text(x + 123, 179, f"D    {rule}(0.34, 0.34) = 0.34", 17, INK)
        d.node(x, 232, f"Join {picked} to A + B", 246, GREEN, MINT)
    d.text(500, 289, "A and B already form a group. C and D are farther apart than either proposed merge.", 15, MID)
    return d.output()


def kmeans_diagram():
    """Show assignment and center updates for an illustrative K of two."""
    d = Diagram("K-means", "Each question goes to the nearest center. Each center moves to "
                "the mean of its assigned questions. Repeat until assignments stabilize.",
                310, "How do the centers move?")
    d.headers((164, "1   Start with two centers"), (500, "2   Assign each question"), (830, "3   Move to the means"))
    # Two banks of four points with means at (−63, 175) and (63, 213).
    points = [(-99, 155), (-68, 127), (-50, 198), (-35, 220),
              (35, 171), (45, 242), (74, 201), (98, 238)]
    for step, origin in enumerate((164, 500, 830)):
        d.rect(origin - 127, 105, 254, 158, PALE, "#d1dfe2")
        for i, (x, y) in enumerate(points):
            color = BLUE if i < 4 else GREEN
            cx, cy = (-99, 155) if i < 4 else (98, 238)
            if step == 2:
                cx, cy = (-63, 175) if i < 4 else (63, 213)
            if step:
                d.path(f"M{origin + x} {y} L{origin + cx} {cy}", color, 1.5, True)
            d.dot(origin + x, y, color if step else LINE, 6)
        for sign, color in [(-1, BLUE), (1, GREEN)]:
            x, y = ((-99, 155) if sign < 0 else (98, 238))
            if step == 2:
                x, y = (sign * 63, 175 if sign < 0 else 213)
            d.diamond(origin + x, y, color)
    d.arrow(298, 185, 366, MID)
    d.arrow(634, 185, 696, MID)
    d.dot(134, 287, MID)
    d.text(151, 293, "Question", 16, MID, "start")
    d.diamond(311, 287, MID)
    d.text(330, 293, "Center", 16, MID, "start")
    d.text(721, 293, "Repeat steps 2 and 3 until stable.", 16, GREEN, bold=True)
    return d.output()
