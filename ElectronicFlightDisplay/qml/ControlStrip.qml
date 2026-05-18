import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// 中间列底部 1/4：快捷控制条（样式与配色独立于 Python 样式表，便于改版）
Rectangle {
    id: root
    color: "#0a100c"
    border.color: "#2a4034"
    border.width: 2
    radius: 2
    // 定义一个共用的样式配置（减少代码冗余）
        QtObject {
            id: stripBtnStyle
            property color normal: "#dce6dc"
            property color hover: "#1a241c"
            property color pressed: "#0c100c"
        }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 6
        spacing: 6

        Label {
            text: "CONTROL / 控制（快捷）"
            color: "#a8c0a8"
            font.pixelSize: 13
            font.bold: true
            Layout.fillWidth: true
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Button {
                text: "ARM"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD ARM")
            }
            Button {
                text: "DISARM"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD DISARM")
            }
            Button {
                text: "TKOF"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD TAKEOFF")
            }
            Button {
                text: "LAND"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD LAND")
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            Button {
                text: "RTL"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD RTL")
            }
            Button {
                text: "HOLD"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD HOLD")
            }
            Button {
                text: "MISSION"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD MISSION START")
            }
            Button {
                text: "GOTO"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD GOTO NEXT")
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            Button {
                text: "RTL"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD RTL")
            }
            Button {
                text: "HOLD"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD HOLD")
            }
            Button {
                text: "MISSION"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD MISSION START")
            }
            Button {
                text: "GOTO"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD GOTO NEXT")
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            Button {
                text: "RTL"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD RTL")
            }
            Button {
                text: "HOLD"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD HOLD")
            }
            Button {
                text: "MISSION"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD MISSION START")
            }
            Button {
                text: "GOTO"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD GOTO NEXT")
            }
             Button {
                text: "GOTO"
                Layout.fillWidth: true
                onClicked: commandBridge.send("CMD GOTO NEXT")
            }
        }

        /*Button {
            id: killBtn
            text: "KILL / 急停"
            Layout.fillWidth: true
            implicitHeight: 32
            palette.buttonText: "#ff3030"
            background: Rectangle {
                implicitHeight: 32
                color: killBtn.pressed ? "#220808" : "#1a0c0c"
                border.color: "#804040"
                border.width: 2
                radius: 2
            }
            onClicked: commandBridge.send("CMD KILL EMERGENCY")
        }*/

        Item {
            Layout.fillHeight: true
        }
    }
}
