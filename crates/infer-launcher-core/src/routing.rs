//! Model request routing: pin_loaded, wildcard glob patterns, alias/config resolution, unknown_model.

use crate::types::{ArtifactEntry, ModelConfig, ModelRoute, UnknownModelPolicy};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub config_id: String,
    pub routed_by: Option<String>,
}

/// Case-insensitive wildcard matcher where `*` matches zero or more characters.
pub fn wildcard_match(pattern: &str, candidate: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let s: Vec<char> = candidate.to_ascii_lowercase().chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_pi, mut star_si) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && p[pi] == s[si] {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_si = si;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_si += 1;
            si = star_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn find_config_by_name<'a>(
    name: &str,
    configs: &'a [ModelConfig],
    artifacts: &[ArtifactEntry],
) -> Option<&'a ModelConfig> {
    if let Some(c) = configs.iter().find(|c| c.id == name) {
        return Some(c);
    }
    if let Some(c) = configs
        .iter()
        .find(|c| c.alias.as_deref() == Some(name) || c.name.eq_ignore_ascii_case(name))
    {
        return Some(c);
    }
    for art in artifacts {
        if (art.name.eq_ignore_ascii_case(name) || art.key == name)
            && let Some(c) = configs.iter().find(|c| c.artifact_key == art.key)
        {
            return Some(c);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_requested_model(
    requested_model: Option<&str>,
    loaded_config_id: Option<&str>,
    pin_loaded: bool,
    routes: &[ModelRoute],
    unknown_policy: UnknownModelPolicy,
    default_model: Option<&str>,
    configs: &[ModelConfig],
    artifacts: &[ArtifactEntry],
) -> Option<ResolvedTarget> {
    if pin_loaded && let Some(loaded) = loaded_config_id {
        return Some(ResolvedTarget {
            config_id: loaded.to_owned(),
            routed_by: Some("pin_loaded".into()),
        });
    }

    if let Some(req) = requested_model
        && !req.trim().is_empty()
    {
        for rule in routes {
            if wildcard_match(&rule.pattern, req) {
                if rule.target == "loaded" {
                    if let Some(loaded) = loaded_config_id {
                        return Some(ResolvedTarget {
                            config_id: loaded.to_owned(),
                            routed_by: Some(format!("route:{}", rule.pattern)),
                        });
                    }
                } else if let Some(cfg) = find_config_by_name(&rule.target, configs, artifacts) {
                    return Some(ResolvedTarget {
                        config_id: cfg.id.clone(),
                        routed_by: Some(format!("route:{}", rule.pattern)),
                    });
                }
            }
        }

        if let Some(cfg) = find_config_by_name(req, configs, artifacts) {
            return Some(ResolvedTarget {
                config_id: cfg.id.clone(),
                routed_by: None,
            });
        }

        match unknown_policy {
            UnknownModelPolicy::Reject => return None,
            UnknownModelPolicy::Loaded => {
                if let Some(loaded) = loaded_config_id {
                    return Some(ResolvedTarget {
                        config_id: loaded.to_owned(),
                        routed_by: Some("unknown_fallback_loaded".into()),
                    });
                }
            }
        }
    }

    if let Some(loaded) = loaded_config_id {
        return Some(ResolvedTarget {
            config_id: loaded.to_owned(),
            routed_by: Some("loaded".into()),
        });
    }
    if let Some(def_key) = default_model
        && let Some(cfg) = find_config_by_name(def_key, configs, artifacts)
    {
        return Some(ResolvedTarget {
            config_id: cfg.id.clone(),
            routed_by: Some("default_model".into()),
        });
    }
    None
}
