---
layout: page
title: "Learning"
permalink: /learning/
nav: true
nav_order: 6
---

Occasional notes from things I am studying or trying to understand more clearly.
{: .ed-lead}

<section class="ed-row" markdown="1">

## Currently studying

### [The logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)

A blog post by nostalgebraist on reading a language model's intermediate guesses. Each layer adds an update to a running vector, and applying the model's final output step to that vector early shows what it would predict at that point. I'm trying it on DeepSeek-R1-Distill-Qwen-1.5B.

</section>

<section class="ed-row" markdown="1">

## JAX

### [Core Concepts Summary](/learning/jax-tutorial-summary/)

A compact note covering key JAX ideas from the tutorial material. [Repository](https://github.com/nisg-phys/Jax_tutorial)

### [Adam from Scratch (Stage 1.5)](/learning/adam-from-scratch-jax/)

Implementing the Adam optimizer directly from its mathematical definition in pure JAX, no Optax.

### [Pytrees Primer](/learning/jax-pytrees-primer/)

Why JAX treats any nested dict/list/tuple of arrays as a single differentiable object, and the handful of functions (`tree_leaves`, `tree_map`) you need to work with one.

### [A Linear Layer: Thinking in Shapes](/learning/jax-linear-layer/)

The `y = xW + b` building block behind every Transformer weight matrix, with worked examples of how `@` handles vectors, batches and sequences, how the bias broadcasts, and why gradients come out the same shape as the parameters.

</section>

<section class="ed-row" markdown="1">

## Physics-Informed Neural Networks

### [PINNs Part 1: Why Physics Belongs in the Loss](/learning/pinns-part1-foundations/)

Why a network that fits its data perfectly can still fail badly outside it, how linear regression, polynomials and neural networks compare at extrapolation, and how adding an equation's residual to the loss fixes it. Includes worked examples of forward versus reverse mode autodiff and of how `jit` traces and caches.

</section>
