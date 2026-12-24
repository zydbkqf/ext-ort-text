<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * ONNX model head (SemanticMatcher). Wraps a core Session and shared Tokenizer.
 */
final class SemanticMatcher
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
     * @return array<int, array<string, mixed>>
     */
    public function matchIds(array $batch, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return void
     */
    public function setReferences(array $references): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function match(string $answer, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
