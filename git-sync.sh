#!/usr/bin/env bash

# ==============================================================================
# Git Commit & Sync Script — Iris-Image (Universal v0.6.0 structure)
# Syncs the local repository with origin and optionally streams CI logs and/or
# publishes a release tag. Adapted from ../PT/git-sync.sh for Iris-Image.
# Usage: ./gitsync.sh [options]
# Options:
#   --sync                  Non-interactive mode (commit, rebase pull & push only)
#   -m, --message "msg"     Commit message (auto-timestamp if left blank)
#   -b, --branch "branch"   Target branch (defaults to current branch)
#   -t, --tag "tag"         Create and push a release tag (e.g., v1.0.0)
#   --skip-ci               Append [skip ci] to the commit message
#   --watch                 Stream benchmark_matrix.yml CI logs via gh after push
#   -v, --version           Show script version
#   -h, --help              Show help message
# ==============================================================================

set -e

# Output colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BOLD='\033[1m'
NC='\033[0m' # No Color

VERSION="v0.6.0"
SYNC_ONLY=false
COMMIT_MSG=""
TARGET_BRANCH=""
RELEASE_TAG=""
SKIP_CI=false
WATCH_CI=false

# --- Parse command-line arguments -----------------------------------------------
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --sync)
            SYNC_ONLY=true
            shift
            ;;
        -m|--message)
            if [[ -n "${2:-}" && ! "$2" =~ ^- ]]; then
                COMMIT_MSG="$2"
                shift 2
            else
                echo -e "${RED}Error: -m/--message requires a value.${NC}"
                exit 1
            fi
            ;;
        -b|--branch)
            if [[ -n "${2:-}" && ! "$2" =~ ^- ]]; then
                TARGET_BRANCH="$2"
                shift 2
            else
                echo -e "${RED}Error: -b/--branch requires a value.${NC}"
                exit 1
            fi
            ;;
        -t|--tag)
            if [[ -n "${2:-}" && ! "$2" =~ ^- ]]; then
                RELEASE_TAG="$2"
                shift 2
            else
                echo -e "${RED}Error: -t/--tag requires a value.${NC}"
                exit 1
            fi
            ;;
        --skip-ci)
            SKIP_CI=true
            shift
            ;;
        --watch)
            WATCH_CI=true
            shift
            ;;
        -v|--version)
            echo -e "gitsync.sh ${VERSION}"
            exit 0
            ;;
        -h|--help|-help|-\?)
            echo -e "${BOLD}Usage:${NC} ./gitsync.sh [options]"
            echo ""
            echo "Options:"
            echo "  --sync                Skip interactive prompts (commit, rebase pull & push)"
            echo "  -m, --message <msg>   Commit message (defaults to timestamp if blank)"
            echo "  -b, --branch <branch> Target branch (defaults to current active branch)"
            echo "  -t, --tag <tag>       Create and push a release tag (e.g. v1.0.0)"
            echo "  --skip-ci             Append [skip ci] to avoid triggering cloud CI builds"
            echo "  --watch               Stream benchmark_matrix.yml CI logs via gh after push"
            echo "  -v, --version         Display script version"
            echo "  -h, --help            Display this help dialog"
            exit 0
            ;;
        *)
            echo -e "${RED}Error: Unknown parameter passed: $1${NC}"
            echo -e "Run ${YELLOW}./gitsync.sh --help${NC} for available options."
            exit 1
            ;;
    esac
done

# --- Ensure we are inside a Git repository --------------------------------------
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo -e "${RED}Error: Not inside a Git repository. Run 'git init' first.${NC}"
    exit 1
fi

echo -e "${BLUE}=== Starting Iris-Image Repo Sync (${VERSION}) ===${NC}"

# 1. Branch resolution
current_branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "main")

if [[ -z "$TARGET_BRANCH" ]]; then
    if [[ "$SYNC_ONLY" == true ]]; then
        TARGET_BRANCH="$current_branch"
    else
        echo -e "${YELLOW}Available local branches:${NC}"
        git branch --format="  %(refname:short)" 2>/dev/null || echo "  $current_branch"
        echo ""
        echo -e "${YELLOW}Remote tracking branches:${NC}"
        git branch -r --format="  %(refname:short)" 2>/dev/null | head -15 || true
        echo ""
        read -r -p "Target branch [$current_branch]: " user_branch
        TARGET_BRANCH=${user_branch:-$current_branch}
    fi
fi

if [[ "$current_branch" != "$TARGET_BRANCH" ]]; then
    echo -e "${YELLOW}Switching to branch '$TARGET_BRANCH'...${NC}"
    git checkout "$TARGET_BRANCH" 2>/dev/null || git checkout -b "$TARGET_BRANCH"
fi

# 2. Stage and commit changes
echo -e "${BLUE}Staging modified files...${NC}"
git add .

if [[ -n "$(git status --porcelain)" ]]; then
    if [[ -z "$COMMIT_MSG" ]]; then
        if [[ "$SYNC_ONLY" == true ]]; then
            COMMIT_MSG="sync: automated update $(date '+%d-%b-%Y %H:%M')"
        else
            read -r -p "Enter commit message (leave blank for auto-timestamp): " user_msg
            COMMIT_MSG=${user_msg:-"$(date '+%d-%b-%Y-T-%H:%M')"}
        fi
    fi

    if [[ "$SKIP_CI" == true && "$COMMIT_MSG" != *"[skip ci]"* ]]; then
        COMMIT_MSG="$COMMIT_MSG [skip ci]"
    fi

    echo -e "${BLUE}Committing changes: ${BOLD}${COMMIT_MSG}${NC}"
    git commit -m "$COMMIT_MSG"
else
    echo -e "${YELLOW}Working tree clean. No new changes to commit.${NC}"
fi

# 3. Rebase-aware remote sync
has_remote=$(git remote 2>/dev/null || true)

if [[ -n "$has_remote" ]]; then
    echo -e "${BLUE}Fetching and rebasing with origin/$TARGET_BRANCH...${NC}"
    git fetch origin "$TARGET_BRANCH" --tags 2>/dev/null || true
    git pull --rebase origin "$TARGET_BRANCH" 2>/dev/null || true

    echo -e "${BLUE}Pushing to origin/$TARGET_BRANCH...${NC}"
    git push origin "$TARGET_BRANCH"
    echo -e "${GREEN}Successfully synced with origin/$TARGET_BRANCH!${NC}"

    # 4. Optional GitHub Actions log streaming
    if [[ "$WATCH_CI" == true ]]; then
        if command -v gh >/dev/null 2>&1; then
            echo -e "${BLUE}Checking for a benchmark_matrix.yml workflow run...${NC}"
            sleep 3
            latest_run=$(gh run list --workflow benchmark_matrix.yml --branch "$TARGET_BRANCH" \
                --limit 1 --json databaseId --jq '.[0].databaseId' 2>/dev/null || true)
            if [[ -z "$latest_run" ]]; then
                latest_run=$(gh run list --branch "$TARGET_BRANCH" --limit 1 \
                    --json databaseId --jq '.[0].databaseId' 2>/dev/null || true)
            fi
            if [[ -n "$latest_run" ]]; then
                echo -e "${BLUE}Streaming CI logs for run #${latest_run}...${NC}"
                gh run watch "$latest_run" || true
            else
                echo -e "${YELLOW}No active CI run found to watch.${NC}"
            fi
        else
            echo -e "${YELLOW}GitHub CLI (gh) not installed. Skipping --watch.${NC}"
        fi
    fi
else
    echo -e "${YELLOW}Notice: No remote configured. Local commit succeeded.${NC}"
fi

# 5. Optional release tagging (interactive prompts skipped in --sync mode)
echo -e "\n${YELLOW}--- Release Pipeline ---${NC}"
if [[ -n "$RELEASE_TAG" ]]; then
    trigger_release="y"
elif [[ "$SYNC_ONLY" == true ]]; then
    trigger_release="n"
else
    read -r -p "Do you want to publish a release tag now? (y/n) [n]: " trigger_release
fi

if [[ "${trigger_release,,}" == "y" ]]; then
    if [[ -z "$RELEASE_TAG" ]]; then
        read -r -p "Enter version tag (e.g. v1.0.0): " RELEASE_TAG
    fi

    if [[ -n "$RELEASE_TAG" ]]; then
        if git rev-parse -q --verify "refs/tags/$RELEASE_TAG" >/dev/null; then
            echo -e "${RED}Warning: Tag '$RELEASE_TAG' already exists!${NC}"
            if [[ "$SYNC_ONLY" == true ]]; then
                echo -e "${YELLOW}Skipping existing tag in --sync mode.${NC}"
                RELEASE_TAG=""
            else
                read -r -p "Do you want to overwrite it? (y/n) [n]: " replace_tag
                if [[ "${replace_tag,,}" == "y" ]]; then
                    git tag -d "$RELEASE_TAG" 2>/dev/null || true
                    if [[ -n "$has_remote" ]]; then
                        git push origin --delete "$RELEASE_TAG" 2>/dev/null || true
                    fi
                else
                    echo -e "${BLUE}Release tagging skipped.${NC}"
                    RELEASE_TAG=""
                fi
            fi
        fi

        if [[ -n "$RELEASE_TAG" ]]; then
            git tag "$RELEASE_TAG"
            if [[ -n "$has_remote" ]]; then
                git push origin "$RELEASE_TAG"
                echo -e "${GREEN}Release tag '$RELEASE_TAG' created and pushed!${NC}"
            else
                echo -e "${GREEN}Release tag '$RELEASE_TAG' created locally.${NC}"
            fi
        fi
    fi
fi

echo -e "\n${GREEN}All operations completed successfully.${NC}"
