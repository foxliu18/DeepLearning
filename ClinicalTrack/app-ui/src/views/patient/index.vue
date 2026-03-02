<script setup lang="ts">
import { markRaw, onMounted, reactive, ref } from "vue";
import PureTable from "@pureadmin/table";
import { getPatientList } from "@/api/patient";
import { useRenderFlicker } from "@/components/ReFlicker";
import { randomGradient } from "@pureadmin/utils";
import { useRenderIcon } from "@/components/ReIcon/src/hooks";
import Iphone from "~icons/ep/iphone";
import splitpane, { ContextProps } from "@/components/ReSplitPane";

const { lastBuildTime } = __APP_INFO__;
const tableDataExpand = ref(false);
const settingLR: ContextProps = reactive({
  minPercent: 20,
  defaultPercent: 60,
  split: "vertical"
});
const activities = [
  {
    content: "支持圆点发光",
    timestamp: lastBuildTime,
    icon: markRaw(useRenderFlicker())
  },
  {
    content: "支持方形发光",
    timestamp: lastBuildTime,
    icon: markRaw(useRenderFlicker({ borderRadius: 0, background: "#67C23A" }))
  },
  {
    content: "支持渐变发光",
    timestamp: lastBuildTime,
    icon: markRaw(
      useRenderFlicker({
        background: randomGradient({
          randomizeHue: true
        })
      })
    )
  },
  {
    content: "支持默认颜色",
    timestamp: lastBuildTime
  },
  {
    content: "支持自定义颜色",
    timestamp: lastBuildTime,
    color: "#F56C6C"
  },
  {
    content: "支持自定义图标",
    timestamp: lastBuildTime,
    color: "transparent",
    icon: useRenderIcon(Iphone, {
      color: "#0bbd87"
    })
  }
];
const columns: TableColumnList = [
  {
    label: "pb_id",
    prop: "pb_id",
    hide: true
  },
  {
    label: "姓名",
    prop: "pb_name",
    width: "200"
  },
  {
    label: "编号",
    prop: "pb_code",
    width: "150"
  },
  {
    label: "电话",
    prop: "pb_phone",
    width: "150"
  },
  {
    label: "来源",
    prop: "pb_source"
  }
];

const childColumns: TableColumnList = [
  {
    label: "Name",
    prop: "name"
  },
  {
    label: "State",
    prop: "state"
  },
  {
    label: "City",
    prop: "city"
  },
  {
    label: "Address",
    prop: "address"
  },
  {
    label: "Zip",
    prop: "zip"
  }
];

onMounted(() => {
  getPatientList().then(res => {
    tableDataExpand.value = res.data;
  });
});

</script>

<template>
  <el-card shadow="never">
    <div class="split-pane">
      <!--    switch parent border: <el-switch v-model="parentBorder" />-->
      <!--    switch child border: <el-switch v-model="childBorder" />-->
      <splitpane :splitSet="settingLR">
        <template #paneL>
          <el-button @click="handleOpen">打开弹窗表单</el-button>
          <el-scrollbar>
            <pure-table :data="tableDataExpand" :columns="columns" />
          </el-scrollbar>
        </template>

        <template #paneR>
          <el-scrollbar>
            <el-timeline class="pl-40!">
              <el-timeline-item
                v-for="(activity, index) in activities"
                :key="index"
                :icon="activity.icon"
                :color="activity.color"
                :timestamp="activity.timestamp"
                placement="bottom"
              >
                <div class="message">
                  vue-pure-admin 第{{ activities.length - index }}个版本发布啦
                </div>
              </el-timeline-item>
            </el-timeline>
          </el-scrollbar>
        </template>
      </splitpane>
    </div>
  </el-card>
</template>

<style lang="scss" scoped>
.split-pane {
  width: 100%;
  height: calc(100vh - 300px);
  font-size: 50px;
  text-align: center;
  border: 1px solid #e5e6eb;

  .dv-a {
    padding-top: 30vh;
    color: rgba($color: dodgerblue, $alpha: 80%);
  }

  .dv-b {
    padding-top: 10vh;
    color: rgba($color: #000, $alpha: 80%);
  }

  .dv-c {
    padding-top: 18vh;
    color: rgba($color: #ce272d, $alpha: 80%);
  }
}
</style>
