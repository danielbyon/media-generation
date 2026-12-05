export type CharacterSummary = {
  character_id: string;
  name: string;
  created_at: string;
  current_revision_id: string;
};

export type CharacterAttribute = {
  key: string;
  value: string;
  locked: boolean;
};

export type ImagePreprocessing = {
  crop: { x: number; y: number; width: number; height: number };
  rotation_degrees: 0 | 90 | 180 | 270;
  flip_horizontal: boolean;
};

export type ProjectReference = {
  artifact_id: string;
  media_type: string;
  format: string;
  width: number;
  height: number;
  file_size: number;
  sha256: string;
  created_at: string;
};

export type CharacterReference = {
  artifact_id: string;
  label: string;
  role: "reference";
  preprocessing: ImagePreprocessing;
  publication_project_id?: string;
  artifact_digest?: string;
};

export type CharacterRevisionReference = Omit<CharacterReference, "role"> & {
  role: "reference" | "source";
};

export type CharacterRevisionSummary = {
  revision_id: string;
  character_id: string;
  revision_number: number;
  predecessor_revision_id: string | null;
  created_at: string;
  snapshot_digest?: string;
};

export type CharacterRevision = CharacterRevisionSummary & {
  creation_project_id: string;
  attributes: CharacterAttribute[];
  references: CharacterRevisionReference[];
};

export type CharacterOperationKind = "create" | "revise";

/** Identifies a save so the browser can check its receipt after a reload. */
export type CharacterOperationMarker = {
  project_id: string;
  operation_key: string;
  kind: CharacterOperationKind;
  character_id: string | null;
  expected_current_revision_id: string | null;
  created_at: string;
};

export const CHARACTER_OPERATION_STORAGE_PREFIX = "media-generation.character-operation.";

export function characterOperationStorageKey(projectId: string): string {
  return `${CHARACTER_OPERATION_STORAGE_PREFIX}${projectId}`;
}

export function readCharacterOperation(projectId: string): CharacterOperationMarker | null {
  try {
    const raw = window.localStorage.getItem(characterOperationStorageKey(projectId));
    const value: unknown = raw === null ? null : JSON.parse(raw);
    if (!isRecord(value)) return null;
    if (
      value.project_id !== projectId ||
      typeof value.operation_key !== "string" ||
      !value.operation_key ||
      (value.kind !== "create" && value.kind !== "revise") ||
      !(value.character_id === null || typeof value.character_id === "string") ||
      !(value.expected_current_revision_id === null || typeof value.expected_current_revision_id === "string") ||
      typeof value.created_at !== "string" ||
      Number.isNaN(Date.parse(value.created_at))
    ) {
      return null;
    }
    if (value.kind === "create" && (value.character_id !== null || value.expected_current_revision_id !== null)) {
      return null;
    }
    if (value.kind === "revise" && (!value.character_id || !value.expected_current_revision_id)) {
      return null;
    }
    return {
      project_id: value.project_id,
      operation_key: value.operation_key,
      kind: value.kind,
      character_id: value.character_id,
      expected_current_revision_id: value.expected_current_revision_id,
      created_at: value.created_at,
    };
  } catch {
    return null;
  }
}

export function writeCharacterOperation(marker: CharacterOperationMarker): boolean {
  try {
    window.localStorage.setItem(characterOperationStorageKey(marker.project_id), JSON.stringify(marker));
    return true;
  } catch {
    return false;
  }
}

export function clearCharacterOperation(projectId: string, operationKey: string): void {
  try {
    if (readCharacterOperation(projectId)?.operation_key === operationKey) {
      window.localStorage.removeItem(characterOperationStorageKey(projectId));
    }
  } catch {
    // Storage may be unavailable in a restricted browser context.
  }
}

export function characterList(value: unknown): CharacterSummary[] {
  return listValue(value, "characters").map((item) => unwrapCharacter(item));
}

export function unwrapCharacter(value: unknown): CharacterSummary {
  const candidate = isRecord(value) && isRecord(value.character) ? value.character : value;
  if (
    !isRecord(candidate) ||
    typeof candidate.character_id !== "string" ||
    typeof candidate.name !== "string" ||
    typeof candidate.created_at !== "string" ||
    typeof candidate.current_revision_id !== "string"
  ) {
    throw new Error("The server returned an invalid character profile.");
  }
  return {
    character_id: candidate.character_id,
    name: candidate.name,
    created_at: candidate.created_at,
    current_revision_id: candidate.current_revision_id,
  };
}

export function revisionList(value: unknown): CharacterRevision[] {
  return listValue(value, "revisions").map((item) => unwrapRevision(item));
}

export function unwrapRevision(value: unknown): CharacterRevision {
  const candidate = isRecord(value) && isRecord(value.revision) ? value.revision : value;
  if (
    !isRecord(candidate) ||
    typeof candidate.revision_id !== "string" ||
    typeof candidate.character_id !== "string" ||
    typeof candidate.revision_number !== "number" ||
    typeof candidate.created_at !== "string" ||
    typeof candidate.creation_project_id !== "string" ||
    !Array.isArray(candidate.attributes) ||
    !Array.isArray(candidate.references)
  ) {
    throw new Error("The server returned an invalid character revision.");
  }
  return {
    revision_id: candidate.revision_id,
    character_id: candidate.character_id,
    revision_number: candidate.revision_number,
    predecessor_revision_id: typeof candidate.predecessor_revision_id === "string" ? candidate.predecessor_revision_id : null,
    created_at: candidate.created_at,
    creation_project_id: candidate.creation_project_id,
    snapshot_digest: typeof candidate.snapshot_digest === "string" ? candidate.snapshot_digest : undefined,
    attributes: candidate.attributes.map((item): CharacterAttribute => {
      if (!isRecord(item) || typeof item.key !== "string" || typeof item.value !== "string") {
        throw new Error("The server returned an invalid character attribute.");
      }
      return { key: item.key, value: item.value, locked: item.locked !== false };
    }),
    references: candidate.references.map((item): CharacterRevisionReference => {
      if (!isRecord(item) || typeof item.artifact_id !== "string") {
        throw new Error("The server returned an invalid character reference.");
      }
      if (item.role !== undefined && item.role !== "reference" && item.role !== "source") {
        throw new Error("The server returned an invalid character reference role.");
      }
      const preprocessing = isRecord(item.preprocessing) ? item.preprocessing : {};
      const crop = isRecord(preprocessing.crop) ? preprocessing.crop : {};
      const rotation = preprocessing.rotation_degrees;
      return {
        artifact_id: item.artifact_id,
        label: typeof item.label === "string" ? item.label : "reference",
        role: item.role === "source" ? "source" : "reference",
        preprocessing: {
          crop: {
            x: typeof crop.x === "number" ? crop.x : 0,
            y: typeof crop.y === "number" ? crop.y : 0,
            width: typeof crop.width === "number" ? crop.width : 1,
            height: typeof crop.height === "number" ? crop.height : 1,
          },
          rotation_degrees: rotation === 90 || rotation === 180 || rotation === 270 ? rotation : 0,
          flip_horizontal: preprocessing.flip_horizontal === true,
        },
        publication_project_id: typeof item.publication_project_id === "string" ? item.publication_project_id : undefined,
        artifact_digest: typeof item.artifact_digest === "string" ? item.artifact_digest : undefined,
      };
    }),
  };
}

function listValue(value: unknown, key: string): unknown[] {
  if (Array.isArray(value)) return value;
  if (isRecord(value) && Array.isArray(value[key])) return value[key];
  throw new Error("The server returned an invalid list response.");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
