<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * ONNX model head (Rewriter). Wraps a core Session and shared Tokenizer.
 */
final class Rewriter
{
    /**
     * @param array<string, mixed> $config
     */
    public function load(array $config): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    public function isLoaded(): bool
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    public function unload(): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array{text: string, truncated: bool, decodeFailed: bool, guard: string}
     */
    public function rewrite(string $text): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
