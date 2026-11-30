-- MySQL 8.0.16+; example database name matches .env.example.
-- Review the name before executing. No DROP or destructive ALTER.
-- UUIDs and UTC timestamps are supplied by the application.
CREATE DATABASE IF NOT EXISTS fyp_procedure_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE fyp_procedure_db;
SET time_zone = '+00:00';

CREATE TABLE IF NOT EXISTS videos (
	id CHAR(36) NOT NULL, 
	original_filename VARCHAR(255) NOT NULL, 
	stored_filename VARCHAR(255) NOT NULL, 
	file_path TEXT NOT NULL, 
	status ENUM('uploaded','queued','processing','completed','failed') NOT NULL, 
	fps DOUBLE, 
	total_frames INTEGER, 
	width INTEGER, 
	height INTEGER, 
	duration_seconds DOUBLE, 
	uploaded_at DATETIME(6) NOT NULL, 
	updated_at DATETIME(6) NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (stored_filename)
)ENGINE=InnoDB CHARSET=utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS procedures (
	id CHAR(36) NOT NULL, 
	video_id CHAR(36) NOT NULL, 
	title VARCHAR(512) NOT NULL, 
	summary TEXT NOT NULL, 
	target_object VARCHAR(512), 
	review_status ENUM('draft','reviewed') NOT NULL DEFAULT 'draft',
	reviewed_at DATETIME(6),
	source_json_path TEXT, 
	docx_path TEXT, 
	pdf_path TEXT, 
	supporting_transitions JSON NOT NULL, 
	unresolved_observations JSON NOT NULL, 
	import_notes JSON NOT NULL, 
	created_at DATETIME(6) NOT NULL, 
	updated_at DATETIME(6) NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(video_id) REFERENCES videos (id) ON DELETE CASCADE,
	INDEX `ix_procedures_video_id` (`video_id`)
)ENGINE=InnoDB CHARSET=utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS processing_jobs (
	id CHAR(36) NOT NULL, 
	video_id CHAR(36) NOT NULL, 
	status ENUM('queued','processing','completed','failed') NOT NULL, 
	current_stage ENUM('object_discovery','hand_object_detection','hoi_evidence','motion_segmentation','visual_interpretation','procedure_reasoning','document_generation'), 
	progress_percent FLOAT NOT NULL, 
	started_at DATETIME(6), 
	completed_at DATETIME(6), 
	error_message TEXT, 
	created_at DATETIME(6) NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT ck_job_progress CHECK (progress_percent >= 0 AND progress_percent <= 100), 
	FOREIGN KEY(video_id) REFERENCES videos (id) ON DELETE CASCADE,
	INDEX `ix_processing_jobs_video_id` (`video_id`)
)ENGINE=InnoDB CHARSET=utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS artifacts (
	id CHAR(36) NOT NULL, 
	video_id CHAR(36) NOT NULL, 
	processing_job_id CHAR(36), 
	artifact_type VARCHAR(80) NOT NULL, 
	file_path TEXT NOT NULL, 
	created_at DATETIME(6) NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(video_id) REFERENCES videos (id) ON DELETE CASCADE, 
	FOREIGN KEY(processing_job_id) REFERENCES processing_jobs (id) ON DELETE SET NULL,
	INDEX `ix_artifacts_processing_job_id` (`processing_job_id`),
	INDEX `ix_artifacts_video_id` (`video_id`)
)ENGINE=InnoDB CHARSET=utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS procedure_steps (
	id CHAR(36) NOT NULL, 
	procedure_id CHAR(36) NOT NULL, 
	step_number INTEGER NOT NULL, 
	instruction TEXT NOT NULL, 
	action TEXT NOT NULL, 
	tool VARCHAR(255) NOT NULL, 
	target VARCHAR(512) NOT NULL, 
	start_time DOUBLE NOT NULL, 
	end_time DOUBLE NOT NULL, 
	confidence_level ENUM('high','medium','low') NULL,
	precaution TEXT NULL, 
	evidence_summary TEXT NOT NULL, 
	uncertainty TEXT NOT NULL, 
	evidence_periods JSON NOT NULL, 
	source_references JSON NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_procedure_step UNIQUE (procedure_id, step_number), 
	CONSTRAINT ck_step_number CHECK (step_number >= 1), 
	CONSTRAINT ck_step_timing CHECK (start_time >= 0 AND end_time >= start_time), 
	FOREIGN KEY(procedure_id) REFERENCES procedures (id) ON DELETE CASCADE,
	INDEX `ix_procedure_steps_procedure_id` (`procedure_id`)
)ENGINE=InnoDB CHARSET=utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS procedure_tools (
	id CHAR(36) NOT NULL, 
	procedure_id CHAR(36) NOT NULL, 
	name VARCHAR(255) NOT NULL, 
	identity_status ENUM('confirmed','candidate','unresolved') NOT NULL, 
	evidence TEXT NOT NULL, 
	uncertainty TEXT NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(procedure_id) REFERENCES procedures (id) ON DELETE CASCADE,
	INDEX `ix_procedure_tools_procedure_id` (`procedure_id`)
)ENGINE=InnoDB CHARSET=utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS generated_draft_saves (
    id CHAR(36) NOT NULL PRIMARY KEY,
    procedure_id CHAR(36) NULL UNIQUE,
    FOREIGN KEY (procedure_id) REFERENCES procedures(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
