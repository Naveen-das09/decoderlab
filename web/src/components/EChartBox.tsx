import { useEffect, useRef } from "react";
import * as echarts from "echarts";

interface EChartBoxProps {
  option: echarts.EChartsCoreOption;
  height?: number;
  renderer?: "svg" | "canvas";
  onPointClick?: (params: unknown) => void;
  chartRefOut?: (instance: echarts.ECharts | null) => void;
}

export function EChartBox({
  option,
  height = 310,
  renderer = "svg",
  onPointClick,
  chartRefOut,
}: EChartBoxProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.ECharts | null>(null);
  const chartRefOutRef = useRef(chartRefOut);
  const optionRef = useRef(option);
  chartRefOutRef.current = chartRefOut;
  optionRef.current = option;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer });
    instanceRef.current = chart;
    chartRefOutRef.current?.(chart);
    chart.setOption(optionRef.current, { notMerge: true });

    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);

    return () => {
      ro.disconnect();
      chartRefOutRef.current?.(null);
      chart.dispose();
      instanceRef.current = null;
    };
  }, [renderer]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    chart.setOption(option, { notMerge: true });
  }, [option]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart || !onPointClick) return;
    chart.off("click");
    chart.on("click", onPointClick);
    return () => {
      chart.off("click");
    };
  }, [onPointClick]);

  return <div ref={containerRef} style={{ width: "100%", height }} />;
}
