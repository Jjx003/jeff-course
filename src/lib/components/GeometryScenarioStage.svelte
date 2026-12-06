<script lang="ts">
  /**
   * GeometryScenarioStage
   *
   * The critique table: one drawing, one geometric fault to find. Plays the
   * role the poker felt and the chess board play for their variants.
   *
   * The figure is authored in the same ```geom fence language the course
   * text uses, so a diagram from a reading can become a scenario by being
   * copied across. A learn step may append extra fence directives - usually
   * an `accent` or an `arrow` - which is how the coach lights up the exact
   * edge it is talking about without the author redrawing the scene.
   */
  import { esc, renderGeomFenceHtml } from '$lib/geometry/diagram.ts';
  import type { GeometryGameSetup } from '$lib/types/course.js';

  interface Props {
    setup: GeometryGameSetup;
    /** Extra fence lines for the current learn step. */
    highlight?: string;
    size?: number;
  }

  let { setup, highlight = '', size = 560 }: Props = $props();

  let rendered = $derived.by(() => {
    const source = highlight ? `${setup.geom}\n${highlight}` : setup.geom;
    const result = renderGeomFenceHtml(source);
    if ('error' in result) {
      const where = result.line ? ` (line ${result.line})` : '';
      return `<p class="geom-stage-error">Figure error: ${esc(result.error + where)}</p>`;
    }
    return result.html;
  });
</script>

<div class="geom-stage" style="max-width:{size}px">
  <!-- eslint-disable-next-line svelte/no-at-html-tags -- authored course content -->
  {@html rendered}
</div>

<style>
  .geom-stage {
    margin: 0 auto;
    width: 100%;
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
  }
  .geom-stage :global(.geom-diagram) {
    margin: 0;
  }
  .geom-stage :global(.geom-diagram svg) {
    width: 100%;
    height: auto;
    background: rgb(var(--jc-bg2));
    border: 1px solid rgb(var(--jc-line2));
    border-radius: 0.6rem;
    padding: 0.5rem;
  }
  .geom-stage :global(.geom-caption) {
    font-size: 0.82rem;
    color: rgb(var(--jc-slate-400));
    text-align: center;
  }
  .geom-stage :global(.geom-stage-error) {
    color: rgb(var(--jc-rose-300));
    font-size: 0.85rem;
  }
</style>
