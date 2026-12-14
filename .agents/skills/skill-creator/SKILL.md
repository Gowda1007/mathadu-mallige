---
name: skill-creator
description: Scaffolds new lean <skill-name>/SKILL.md bundles (< 400 tokens) following Antigravity directory and frontmatter standards.
---

# Skill Creator

1. Create `.agents/skills/<skill-name>/SKILL.md` using lowercase kebab-case for `<skill-name>`.
2. Start with YAML frontmatter containing only `name` and a concise 1-sentence `description`.
3. Keep the body under **400 tokens** (~30 lines): numbered steps, exact tool/command names, and zero filler prose.
4. Run `harness_audit_workspace()` to confirm `oversized_skills` remains empty.
