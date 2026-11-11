import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DocumentUploader } from '../components/Documents/DocumentUploader';
import { MAX_DOCUMENT_SIZE_BYTES } from '../hooks/useDocuments';

describe('DocumentUploader', () => {
  it('updates drag-over visual state and accepts valid dropped PDF/TXT/MD files', () => {
    const onUpload = vi.fn();
    render(<DocumentUploader onUpload={onUpload} />);

    const dropzone = screen.getByTestId('document-dropzone');
    expect(dropzone).toHaveAttribute('data-dragging', 'false');

    fireEvent.dragEnter(dropzone, { dataTransfer: { files: [] } });
    expect(dropzone).toHaveAttribute('data-dragging', 'true');

    const validTxt = new File(['Hello world'], 'notes.txt', { type: 'text/plain' });
    const validMd = new File(['# Heading'], 'readme.md', { type: 'text/markdown' });

    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [validTxt, validMd],
      },
    });

    expect(dropzone).toHaveAttribute('data-dragging', 'false');
    expect(onUpload).toHaveBeenCalledTimes(1);
    expect(onUpload).toHaveBeenCalledWith([validTxt, validMd]);
    expect(screen.queryByTestId('upload-validation-error')).not.toBeInTheDocument();
  });

  it('rejects unsupported file types and files exceeding 20 MB without calling onUpload', () => {
    const onUpload = vi.fn();
    render(<DocumentUploader onUpload={onUpload} />);

    const input = screen.getByTestId('document-file-input') as HTMLInputElement;

    const badExe = new File(['MZ'], 'payload.exe', { type: 'application/octet-stream' });
    fireEvent.change(input, { target: { files: [badExe] } });

    expect(onUpload).not.toHaveBeenCalled();
    expect(screen.getByTestId('upload-validation-error')).toHaveTextContent(
      /unsupported file type/i,
    );

    const oversized = new File(['x'], 'huge.pdf', { type: 'application/pdf' });
    Object.defineProperty(oversized, 'size', {
      value: MAX_DOCUMENT_SIZE_BYTES + 1024,
    });
    fireEvent.change(input, { target: { files: [oversized] } });

    expect(onUpload).not.toHaveBeenCalled();
    expect(screen.getByTestId('upload-validation-error')).toHaveTextContent(/20 MB/i);
  });

  it('renders upload progress bars while ingesting files', () => {
    render(
      <DocumentUploader
        onUpload={vi.fn()}
        isUploading={true}
        uploadProgress={{
          overallProgress: 40,
          items: [
            {
              filename: 'architecture.pdf',
              sizeBytes: 102400,
              status: 'uploading',
              progress: 40,
            },
          ],
        }}
      />,
    );

    expect(screen.getByTestId('upload-progress-list')).toBeInTheDocument();
    expect(screen.getByText('architecture.pdf')).toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '40');
  });

  it('allows dismissing validation error banner and displays per-file upload error details', async () => {
    render(
      <DocumentUploader
        onUpload={vi.fn()}
        uploadProgress={{
          overallProgress: 0,
          items: [
            {
              filename: 'corrupt.pdf',
              sizeBytes: 512,
              status: 'error',
              progress: 0,
              error: 'Malformed or corrupted file "corrupt.pdf"',
            },
          ],
        }}
      />,
    );

    expect(screen.getByText('Failed')).toBeInTheDocument();
    expect(
      screen.getByText('Malformed or corrupted file "corrupt.pdf"'),
    ).toBeInTheDocument();

    const input = screen.getByTestId('document-file-input') as HTMLInputElement;
    const emptyFile = new File([], 'empty.txt', { type: 'text/plain' });
    fireEvent.change(input, { target: { files: [emptyFile] } });

    expect(screen.getByTestId('upload-validation-error')).toHaveTextContent(/empty/i);
    await userEvent.click(
      screen.getByRole('button', { name: /dismiss upload validation error/i }),
    );
    expect(screen.queryByTestId('upload-validation-error')).not.toBeInTheDocument();
  });
});
