from langchain.tools import tool
import pypandoc
# from weasyprint import HTML
import markdown
from playwright.sync_api import sync_playwright
from markdown_pdf import MarkdownPdf, Section


@tool
def markdown_to_pdf(markdown_text: str, output_file: str = "research_proposal.pdf") -> str:
    """
    Converts a Markdown string to a PDF file without using LaTeX.

    :param markdown_text: The Markdown content to convert
    :param output_file: Path to save the resulting PDF
    :return: A message with the saved PDF path
    """

    pdf = MarkdownPdf()
    pdf.add_section(Section(markdown_text))
    pdf.save(output_file)

    return f"PDF saved as {output_file}"


if __name__ == '__main__':
    pass
    # markdown_to_pdf(markdown_text="# Generalizable, Robot‑Agnostic Policy Transfer via Multi‑Modal Retrieval and Curriculum Learning\n\n## Introduction\nRobotic autonomy is increasingly required to operate across a spectrum of embodiments and task domains.  Existing policy‑learning methods either overfit to a single morphology or demand prohibitive amounts of data when transferred to new robots.  This work proposes a robot‑agnostic, generalizable framework that abstracts embodiment‑specific details while preserving essential kinematic and dynamic properties.  By leveraging representation learning, sub‑trajectory retrieval, and curriculum‑driven simulation‑to‑real fine‑tuning, the framework enables a single policy to adapt efficiently to diverse morphologies and tasks.\n\n## Related Works\nRecent literature converges on three intertwined challenges: data efficiency, embodiment generalization, and rapid adaptation to new environments.  Retrieval‑based methods such as **STRAP** exploit shared low‑level behaviors by retrieving sub‑trajectories, improving data efficiency over full‑trajectory approaches.  **RT‑Trajectory** introduces human sketches to condition policies, offering an intuitive interface for novel tasks.  Simulation‑guided fine‑tuning frameworks (e.g., **Simulation‑Guided Fine‑Tuning**) address data scarcity in the real world by steering exploration with a simulation‑learned value function.  Concept discovery methods like **AutoCGP** and video‑based dense‑correspondence approaches reduce dependence on explicit action labels, each providing task‑agnostic representations that facilitate cross‑robot generalization.  Together these works illustrate a spectrum of modalities—trajectory segments, human sketches, simulation priors, learned concepts, and video correspondences—that tackle overlapping problems of generalization, data efficiency, and real‑world deployment.\n\n## Proposed Research and Novelty\nThe proposed framework integrates the strengths of these prior works into a cohesive, modular architecture:\n1. **Concept‑Enhanced Retrieval Module** – Sub‑trajectories are clustered into a taxonomy of manipulation primitives (e.g., grasp, lift, rotate).  These high‑level actions serve as building blocks for the policy, reducing reliance on raw trajectory data.\n2. **Sketch‑Video Fusion Interface** – Users provide a coarse sketch of the desired task; the system projects this sketch into a shared visual embedding derived from dense‑correspondence video.  The resulting representation aligns human intent with robot‑agnostic policy inputs.\n3. **Curriculum‑Driven Simulation‑to‑Real Fine‑Tuning** – Retrieved sub‑trajectories form a curriculum in simulation, starting with high‑confidence segments and progressively increasing complexity.  A simulation‑learned value function guides real‑world exploration, dramatically cutting sample complexity.\n4. **Cross‑Robot Latent Alignment** – A shared latent space, learned from dense frame correspondences across multiple embodiments, allows policies to be trained once and transferred zero‑shot to unseen robots by projecting their sensory inputs into the same representation.\n5. **Modular Policy Architecture** – A hierarchical policy selects manipulation primitives at a high level, while low‑level controllers execute them using retrieved sub‑trajectories.  This modularity enables independent improvement of each component and facilitates ablation studies.\n6. **Human‑In‑the‑Loop Validation Loop** – A lightweight feedback mechanism corrects or refines sketch‑derived task specifications in real time, ensuring alignment between user intent and policy execution.\n\nCollectively, these contributions create a framework that abstracts embodiment details, fuses multiple modalities—trajectory, visual, and human intent—and achieves truly generalizable, data‑efficient robotic control across diverse embodiments and task domains.\n")